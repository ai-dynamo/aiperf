// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Characterize warmup-budget sensitivity for this native-default fixture.
//!
//! Different profiling vectors do not prove a continuous draw frontier. Owned
//! phase construction and final-admission prefetch corrupt that frontier.

use crate::common;
use common::*;

/// Conversations in this small native-default characterization corpus.
const CONVERSATIONS: u32 = 8;
/// Profiling requests issued by both runs.
const REQUEST_COUNT: usize = 8;
/// The two warmup budgets compared; the only differing input between runs.
const SHORT_WARMUP: usize = 2;
const LONG_WARMUP: usize = 6;

/// Issued requests' dataset identities in dispatch order, not all sampler calls.
fn draws(r: &RunResult, phase: &str) -> Vec<String> {
    let mut rows: Vec<(i64, String)> = r
        .artifacts
        .jsonl()
        .iter()
        .map(|record| &record["metadata"])
        .filter(|m| m["benchmark_phase"] == phase)
        .map(|m| {
            (
                m["global_dispatch_index"]
                    .as_i64()
                    .expect("per-record global_dispatch_index"),
                m["conversation_id"]
                    .as_str()
                    .expect("per-record conversation_id")
                    .to_string(),
            )
        })
        .collect();
    rows.sort();
    rows.into_iter().map(|(_, id)| id).collect()
}

/// One serialized single-worker run whose only varying input is the number of
/// warmup requests drawn before profiling starts.
fn run_with_warmup(h: &AIPerfHarness, warmup: usize, subdir: &str) -> RunResult {
    let r = h.run_in(
        &format!(
            "--model {DEFAULT_MODEL} \
             --url {} \
             --endpoint-type chat \
             --num-conversations {CONVERSATIONS} \
             --dataset-sampling-strategy random \
             --random-seed 20260903 \
             --warmup-request-count {warmup} \
             --request-count {REQUEST_COUNT} \
             --concurrency 1 \
             --workers-max 1 \
             --ui simple",
            h.mock.url
        ),
        subdir,
    );
    assert!(r.success(), "run with {warmup} warmup requests failed");
    r
}

#[tokio::test]
async fn test_profiling_sample_changes_with_warmup_budget() {
    let h = AIPerfHarness::new().await;

    let short = run_with_warmup(&h, SHORT_WARMUP, "warmup_short");
    let long = run_with_warmup(&h, LONG_WARMUP, "warmup_long");

    let short_warmup = draws(&short, "warmup");
    let long_warmup = draws(&long, "warmup");
    let short_profiling = draws(&short, "profiling");
    let long_profiling = draws(&long, "profiling");
    assert_eq!(short_warmup.len(), SHORT_WARMUP);
    assert_eq!(long_warmup.len(), LONG_WARMUP);
    assert_eq!(short_profiling.len(), REQUEST_COUNT);
    assert_eq!(long_profiling.len(), REQUEST_COUNT);

    // This fixture is sensitive to the warmup budget, but says nothing about
    // the exact sampler-call offset or issued-request continuity.
    assert_ne!(
        short_profiling, long_profiling,
        "this fixture's profiling sample must change with the warmup budget"
    );
}

/// The canonical warmup+profiling shape is a two-concrete-phase
/// workflow, so it writes `phase_manifest.json` plus the `phases/<name>/`
/// summary pair for both phases — the oracle's per-phase bundle policy.
#[tokio::test]
async fn canonical_warmup_profiling_run_writes_the_phase_manifest_bundle() {
    let h = AIPerfHarness::new().await;
    let r = run_with_warmup(&h, SHORT_WARMUP, "manifest_bundle");

    let manifest_path = r
        .artifacts
        .find_file("**/phase_manifest.json")
        .expect("canonical warmup+profiling runs write phase_manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(manifest_path).unwrap()).unwrap();
    assert_eq!(manifest["schema_version"], serde_json::json!(1));
    let phases = manifest["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0]["phase_name"], serde_json::json!("warmup"));
    assert_eq!(phases[0]["phase_kind"], serde_json::json!("warmup"));
    assert_eq!(phases[0]["profiling_index"], serde_json::Value::Null);
    assert_eq!(
        phases[0]["successful_request_count"],
        serde_json::json!(SHORT_WARMUP)
    );
    assert_eq!(phases[0]["error_request_count"], serde_json::json!(0));
    assert_eq!(phases[0]["error_summary"], serde_json::json!([]));
    assert_eq!(phases[1]["phase_name"], serde_json::json!("profiling"));
    assert_eq!(phases[1]["profiling_index"], serde_json::json!(0));
    assert_eq!(
        phases[1]["successful_request_count"],
        serde_json::json!(REQUEST_COUNT)
    );
    assert_eq!(phases[1]["error_request_count"], serde_json::json!(0));
    assert_eq!(phases[1]["error_summary"], serde_json::json!([]));
    // Both phases' summary pairs exist next to the manifest.
    for phase in ["warmup", "profiling"] {
        let json = r
            .artifacts
            .find_file(&format!("**/phases/{phase}/profile_export_aiperf.json"))
            .unwrap_or_else(|| panic!("phases/{phase}/ summary JSON missing"));
        let csv = r
            .artifacts
            .find_file(&format!("**/phases/{phase}/profile_export_aiperf.csv"))
            .unwrap_or_else(|| panic!("phases/{phase}/ summary CSV missing"));
        assert!(json.is_file() && csv.is_file());
    }

    // The manifest's epoch phase start must not postdate the
    // phase's own work — each entry starts at or before its first record's
    // wall-clock credit issue.
    let records = r.artifacts.jsonl();
    for (index, phase) in ["warmup", "profiling"].iter().enumerate() {
        let first_credit_epoch = records
            .iter()
            .filter(|row| row["metadata"]["benchmark_phase"] == *phase)
            .filter_map(|row| row["metadata"]["credit_issued_ns"].as_i64())
            .min()
            .unwrap_or_else(|| panic!("{phase} records carry wall-clock issue stamps"));
        let phase_start = phases[index]["start_ns"]
            .as_i64()
            .expect("manifest phase start_ns");
        assert!(
            phase_start <= first_credit_epoch,
            "{phase}: manifest start {phase_start} must not postdate the first \
             credit issue {first_credit_epoch}"
        );
    }
}

/// A lone profiling phase is a one-concrete-phase workflow, so the
/// oracle writes neither `phases/` exports nor `phase_manifest.json`.
#[tokio::test]
async fn lone_profiling_run_writes_no_phase_bundle() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --num-conversations 2 --request-count 2 --concurrency 1 \
         --workers-max 1 --ui simple",
        h.mock.url
    ));
    assert!(r.success(), "single-phase run failed: {}", r.stderr);
    assert!(
        r.artifacts.find_file("**/phase_manifest.json").is_none(),
        "a lone profiling phase must not write phase_manifest.json"
    );
    assert!(
        r.artifacts.find_file("**/phases/**").is_none(),
        "a lone profiling phase must not write per-phase exports"
    );
}

/// A public native profile run exports the redacted
/// invocation in `run_info.cli_command` (never null) and materializes the
/// oracle's top-level default sink policy keys without inventing `input_config.export`.
#[tokio::test]
async fn profile_run_exports_cli_command_and_default_sink_keys() {
    let h = AIPerfHarness::new().await;
    let r = run_with_warmup(&h, SHORT_WARMUP, "cli_command_witness");
    let summary = r.artifacts.json();

    let cli_command = summary["run_info"]["cli_command"]
        .as_str()
        .expect("run_info.cli_command must be a string on a public profile run");
    assert!(
        cli_command.starts_with("aiperf profile"),
        "captured command names the profile invocation: {cli_command}"
    );
    assert!(
        cli_command.contains("--warmup-request-count 2"),
        "captured command carries the invocation's flags: {cli_command}"
    );

    let input_config = summary["input_config"]
        .as_object()
        .expect("input_config object");
    assert!(
        !input_config.contains_key("export"),
        "no unauthored native sink envelope"
    );
    for key in ["otel", "mlflow", "wandb"] {
        assert_eq!(
            input_config.get(key),
            Some(&serde_json::json!({})),
            "input_config materializes the default {key} sink policy"
        );
    }
}

/// On the SHARDED path (`--workers-max 2`), the canonical
/// warmup+profiling bundle carries the same runtime facts as a single-worker
/// run — counts, epoch timestamps, and per-phase error groups in BOTH the
/// manifest entries and the per-phase summary JSONs (the oracle supplies the
/// phase's `error_summary` to both artifacts; its phase timestamps are epoch
/// `time.time_ns()`).
#[tokio::test]
async fn sharded_canonical_run_writes_complete_phase_manifest_bundles() {
    const WARMUP_REQUESTS: u64 = 4;
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        // The mock's `error_rate` is a PERCENT (v * 100.0 >= rate passes):
        // 50.0 injects a seeded-500 on every other request on average, so
        // both phases see failures without risking an all-failed phase.
        error_rate: 50.0,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run_in(
        &format!(
            "--model {DEFAULT_MODEL} \
             --url {} \
             --endpoint-type chat \
             --num-conversations {CONVERSATIONS} \
             --dataset-sampling-strategy random \
             --random-seed 20260903 \
             --warmup-request-count {WARMUP_REQUESTS} \
             --request-count {REQUEST_COUNT} \
             --concurrency 2 \
             --workers-max 2 \
             --ui simple",
            h.mock.url
        ),
        "sharded_manifest_bundle",
    );
    assert!(r.success(), "sharded run failed: {}", r.stderr);

    let manifest_path = r
        .artifacts
        .find_file("**/phase_manifest.json")
        .expect("canonical warmup+profiling runs write phase_manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(manifest_path).unwrap()).unwrap();
    let phases = manifest["phases"].as_array().unwrap();
    assert_eq!(phases.len(), 2);
    let records = r.artifacts.jsonl();
    // 2020-01-01 in epoch ns: anything above it cannot be run-relative.
    const EPOCH_FLOOR_NS: i64 = 1_577_836_800_000_000_000;
    for (index, (name, total)) in [
        ("warmup", WARMUP_REQUESTS),
        ("profiling", REQUEST_COUNT as u64),
    ]
    .iter()
    .enumerate()
    {
        let entry = &phases[index];
        assert_eq!(entry["phase_name"], serde_json::json!(name));
        let successful = entry["successful_request_count"].as_u64().unwrap();
        let errors = entry["error_request_count"].as_u64().unwrap();
        assert_eq!(
            successful + errors,
            *total,
            "{name}: manifest counts must cover every issued request"
        );
        assert!(
            errors >= 1,
            "{name}: the seeded 50% error rate leaves at least one failure"
        );
        let summary = entry["error_summary"].as_array().unwrap();
        assert_eq!(
            summary
                .iter()
                .map(|group| group["count"].as_u64().unwrap())
                .sum::<u64>(),
            errors,
            "{name}: every manifest error must belong to exactly one group"
        );
        assert!(
            summary.iter().any(|group| {
                group["error_details"]["code"] == 500 && group["count"].as_u64().unwrap() >= 1
            }),
            "{name}: manifest entry carries the grouped 500s: {entry}"
        );
        let start_ns = entry["start_ns"].as_i64().expect("manifest start_ns");
        let end_ns = entry["end_ns"].as_i64().expect("manifest end_ns");
        assert!(
            start_ns > EPOCH_FLOOR_NS && end_ns > start_ns,
            "{name}: manifest timestamps are epoch ns, not run-relative: \
             start={start_ns} end={end_ns}"
        );
        // The phase's manifest start must not postdate its own
        // first wall-clock credit issue (the anchor projection, not the
        // origin-plus-stamp overshoot).
        let first_credit_epoch = records
            .iter()
            .filter(|row| row["metadata"]["benchmark_phase"] == *name)
            .filter_map(|row| row["metadata"]["credit_issued_ns"].as_i64())
            .min()
            .unwrap_or_else(|| panic!("{name} records carry wall-clock issue stamps"));
        assert!(
            start_ns <= first_credit_epoch,
            "{name}: manifest start {start_ns} must not postdate the first \
             credit issue {first_credit_epoch}"
        );

        // The same phase error summary must reach the per-phase export
        // (the oracle supplies it to both).
        let phase_json_path = r
            .artifacts
            .find_file(&format!("**/phases/{name}/profile_export_aiperf.json"))
            .unwrap_or_else(|| panic!("phases/{name}/ summary JSON missing"));
        let phase_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(phase_json_path).unwrap()).unwrap();
        let phase_groups = phase_json["error_summary"].as_array().unwrap();
        assert_eq!(
            phase_groups
                .iter()
                .map(|group| group["count"].as_u64().unwrap())
                .sum::<u64>(),
            errors,
            "{name}: phase-summary grouped counts match error_request_count"
        );
        let ordered_keys = |groups: &[serde_json::Value]| {
            groups
                .iter()
                .map(|group| {
                    let details = &group["error_details"];
                    (
                        details["code"].clone(),
                        details["type"].clone(),
                        details["message"].clone(),
                    )
                })
                .collect::<Vec<_>>()
        };
        // Both artifacts consume the same grouped-errors vector. This asserts
        // cross-surface projection agreement, not an independent ordering oracle;
        // records-level and artifact-writer witnesses pin the completion-key rule.
        assert_eq!(
            ordered_keys(phase_groups),
            ordered_keys(summary),
            "{name}: manifest and phase summary preserve identical group order"
        );
        assert!(
            phase_groups.iter().any(|group| {
                group["error_details"]["code"] == 500 && group["count"].as_u64().unwrap() >= 1
            }),
            "phases/{name}/ summary JSON carries the phase's error groups: \
             {phase_groups:?}"
        );
    }
}

/// An authored `--profile-export-prefix` renames the per-phase
/// summary pair, and the manifest's `metrics_json`/`metrics_csv` pointers
/// must name the SAME files (the oracle's `_write_phase_export` writes under
/// the config-resolved name and records that name). Pinned on the
/// single-worker AND the sharded path.
#[tokio::test]
async fn custom_export_prefix_renames_phase_exports_and_the_manifest_pointers() {
    const PREFIX: &str = "custom_probe";
    for (subdir, workers_args) in [
        ("prefix_w1", "--workers-max 1"),
        ("prefix_w2", "--workers-max 2"),
    ] {
        let h = AIPerfHarness::new().await;
        let r = h.run_in(
            &format!(
                "--model {DEFAULT_MODEL} \
                 --url {} \
                 --endpoint-type chat \
                 --num-conversations 4 \
                 --dataset-sampling-strategy random \
                 --random-seed 20260903 \
                 --warmup-request-count 2 \
                 --request-count 4 \
                 --concurrency 1 \
                 --profile-export-prefix {PREFIX} \
                 --ui simple {workers_args}",
                h.mock.url
            ),
            subdir,
        );
        assert!(r.success(), "{subdir}: run failed: {}", r.stderr);
        let manifest_path = r
            .artifacts
            .find_file("**/phase_manifest.json")
            .expect("canonical warmup+profiling runs write phase_manifest.json");
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(manifest_path).unwrap()).unwrap();
        for entry in manifest["phases"].as_array().unwrap() {
            let name = entry["phase_name"].as_str().unwrap();
            let json_rel = entry["metrics_json"].as_str().unwrap();
            let csv_rel = entry["metrics_csv"].as_str().unwrap();
            assert_eq!(json_rel, format!("phases/{name}/{PREFIX}.json"), "{subdir}");
            assert_eq!(csv_rel, format!("phases/{name}/{PREFIX}.csv"), "{subdir}");
            assert!(
                r.artifacts
                    .find_file(&format!("**/phases/{name}/{PREFIX}.json"))
                    .is_some(),
                "{subdir}: the manifest's metrics_json target must exist"
            );
            assert!(
                r.artifacts
                    .find_file(&format!("**/phases/{name}/{PREFIX}.csv"))
                    .is_some(),
                "{subdir}: the manifest's metrics_csv target must exist"
            );
            assert!(
                r.artifacts
                    .find_file(&format!("**/phases/{name}/profile_export_aiperf.json"))
                    .is_none(),
                "{subdir}: no default-named file may survive under an authored prefix"
            );
        }
    }
}
