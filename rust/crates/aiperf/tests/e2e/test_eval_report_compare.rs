// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval report` / `aiperf eval compare` end-to-end: byte-equal report goldens over a committed fixture run directory;
//! verdict/exit-code coverage over constructed within, outside and
//! inconclusive pairs; the mock-backed echo A/A pair; the comparability
//! mismatch NEGATIVE; and the share-safety canary.
//!
//! The committed goldens' report values are hand-verified where they are
//! derived (this module's comments), and the seeded comparison statistics
//! are pinned by the independent oracle at the unit level (claim 1).

#![cfg(unix)]

use std::fs;
use std::path::{Path, PathBuf};

use aiperf_mock_server::MockServerConfig;
use serde_json::Value;

use crate::common::AIPerfHarness;

/// The committed fixture root.
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/eval_report_compare");

/// The claim-5 canaries: the fixture plans' endpoint URL, model name and
/// `api_key_env` variable name, the environment value (set for the compare
/// process only), and the private task's raw id and repository prefix.
const CANARIES: [&str; 6] = [
    "canary-9f3e7.internal.example",
    "9317",
    "canary-model-xq42-ultra",
    "CANARY_SECRET_KEY_XQ42",
    "sk-canary-value-77",
    "acme__secretproj",
];
/// The private task id's keyed hash under DIR_A's report_hash_key
/// (Python hmac/hashlib oracle; pinned by the id_hash unit tests).
const PRIVATE_TASK_HASH_A: &str = "994cfd0a52a846ac";
/// Its keyed repository-cluster label under DIR_A's key.
const PRIVATE_REPO_HASH_A: &str = "4b2fce1a254e2090";
/// The same private task and cluster hashed under DIR_B's key: the
/// two-directory compare joins on the raw id and prints DIR_A's hash, so
/// these must never appear.
const PRIVATE_TASK_HASH_B: &str = "a0a6703cba4180bc";
/// Its keyed repository-cluster label under DIR_B's key.
const PRIVATE_REPO_HASH_B: &str = "4b7797819d0f9356";

/// Copies a fixture run directory into a fresh temporary directory (report
/// writes into the run directory, so the test never mutates the committed
/// fixture).
fn copy_fixture(name: &str, parent: &Path) -> PathBuf {
    let source = Path::new(FIXTURES).join(name);
    let destination = parent.join(name);
    let mut files = Vec::new();
    walk(&source, &mut files);
    for from in files {
        let target = destination.join(from.strip_prefix(&source).unwrap());
        fs::create_dir_all(target.parent().unwrap()).unwrap();
        fs::copy(&from, &target).unwrap();
    }
    destination
}

/// Collects a directory tree's files.
fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}

/// Asserts none of the canary strings appear in the bytes.
fn assert_no_canaries(bytes: &[u8], what: &str) {
    let text = String::from_utf8_lossy(bytes);
    for canary in CANARIES {
        assert!(
            !text.contains(canary),
            "{what} contains the canary {canary:?}"
        );
    }
}

/// Claim 2, report half: `eval report` on the committed fixture run
/// directory writes `report.json`/`report.md` byte-equal to the goldens.
#[tokio::test]
async fn report_writes_byte_equal_goldens() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let run_dir = copy_fixture("report_rich", temp.path());
    let result = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
    assert!(result.success(), "eval report failed: {}", result.stderr);
    assert!(
        result.stdout.contains(
            "profile bf16: 2 passed / 6 eligible, 1 excluded, 1 unscored, 1 infrastructure-failed, 0 harness-faulted — complete: false"
        ),
        "stdout headline: {}",
        result.stdout
    );
    // User-chosen run-directory aliases behave like resume/regrade: resolve
    // the root once while retaining strict no-follow artifact reads underneath.
    let alias = temp.path().join("run-alias");
    std::os::unix::fs::symlink(&run_dir, &alias).unwrap();
    let aliased = harness.run_no_server(&format!("eval report '{}'", alias.display()));
    assert!(
        aliased.success(),
        "aliased eval report failed: {}",
        aliased.stderr
    );
    assert!(
        aliased
            .stdout
            .contains(run_dir.canonicalize().unwrap().to_str().unwrap())
    );
    for (name, golden_name) in [
        ("report.json", "report_rich.report.json"),
        ("report.md", "report_rich.report.md"),
    ] {
        let written = fs::read(run_dir.join(name)).unwrap();
        let golden = fs::read(Path::new(FIXTURES).join("goldens").join(golden_name)).unwrap();
        assert_eq!(
            written, golden,
            "{name} diverged from the committed golden; hand-verify the new bytes (counts, v \
             unscored, histograms) against the fixture before re-committing the golden"
        );
    }
}

/// The emitted report's operational rates and histograms cover an ineligible
/// task's recorded repetitions, while the three pass estimators stay over
/// eligible tasks and a `not_run` repetition is excluded from the recorded
/// population.
///
/// This runs the real CLI over a fixture whose ineligible task
/// (`astropy__astropy-7606`) carries actual repetitions: one recorded limit
/// stop and one planned-but-never-run repetition that still has counters. The
/// `report_rich` golden's ineligible task has no repetitions at all, so a
/// reader/bridge/writer regression that drops ineligible repetitions would
/// leave that golden green while publishing wrong rates. The assertions below
/// pin the emitted artifact values, not just byte equality.
#[tokio::test]
async fn ineligible_repetitions_reach_the_emitted_report() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let run_dir = copy_fixture("report_ineligible", temp.path());
    let result = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
    assert!(result.success(), "eval report failed: {}", result.stderr);
    let report: Value =
        serde_json::from_slice(&fs::read(run_dir.join("report.json")).unwrap()).unwrap();
    let profile = &report["profiles"]["bf16"];

    // The ineligible task keeps its real repetitions in the emitted artifact.
    let ineligible = profile["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["task"] == "astropy__astropy-7606")
        .expect("the ineligible task appears in the emitted report");
    assert_eq!(ineligible["eligible"], false);
    assert_eq!(ineligible["ineligible_reason"], "oracle_failed");
    let reps = ineligible["repetitions"].as_array().unwrap();
    assert_eq!(reps.len(), 2, "both ineligible repetitions are retained");
    assert_eq!(reps[0]["classification"], "scored");
    assert_eq!(reps[0]["limit"], "model_calls");
    assert_eq!(reps[0]["model_calls"], 3);
    assert_eq!(reps[0]["format_errors"], 2);
    assert_eq!(reps[1]["classification"], "infrastructure_failed");
    assert_eq!(reps[1]["reason"], "not_run");

    // Operational rates and histograms cover every recorded repetition of
    // every task. Eligible-only accumulation would read 2/45 and 1/9.
    assert_eq!(profile["format_error_rate"]["numerator"], 4);
    assert_eq!(profile["format_error_rate"]["denominator"], 48);
    assert_eq!(profile["limit_hit_rate"]["numerator"], 2);
    assert_eq!(profile["limit_hit_rate"]["denominator"], 10);
    assert_eq!(profile["limit_hit_rate"]["by_limit"]["model_calls"], 2);
    assert_eq!(profile["stop_reason_histogram"]["limit"], 2);
    assert_eq!(profile["stop_reason_histogram"]["submitted"], 6);
    assert_eq!(profile["stop_reason_histogram"]["cancelled"], 1);
    assert_eq!(profile["stop_reason_histogram"]["sandbox_lost"], 1);
    assert_eq!(profile["turns_to_submit_histogram"]["5"], 2);
    assert_eq!(profile["turns_to_submit_histogram"]["7"], 1);
    assert_eq!(profile["turns_to_submit_histogram"]["9"], 2);
    assert_eq!(profile["turns_to_submit_histogram"]["3"], 1);

    // `not_run` is not a recorded repetition: it contributes neither to the
    // limit-hit denominator (10, not 11) nor to the format-error counters
    // (4/48, not 5/52).
    assert_eq!(profile["limit_hit_rate"]["denominator"], 10);
    assert_eq!(profile["format_error_rate"]["denominator"], 48);

    // Eligibility still bounds all three pass estimators.
    assert_eq!(profile["eligible"], 6);
    assert_eq!(profile["pass_at_1"]["estimate"], 0.5);
    assert_eq!(profile["pass_at_1"]["tasks"], 3);
    assert_eq!(profile["pass_at_k"]["k"], 2);
    assert_eq!(profile["pass_at_k"]["estimate"], 0.6666666666666666);
    assert_eq!(profile["pass_at_k"]["tasks"], 3);
    assert_eq!(profile["pass_pow_k"]["k"], 2);
    assert_eq!(profile["pass_pow_k"]["estimate"], 0.4166666666666667);
    assert_eq!(profile["pass_pow_k"]["tasks"], 3);
}

/// Claim 2, compare half: within, outside and inconclusive fixture pairs
/// print the verdict, flips, `tolerance_source`, resolution and
/// `repetitions_needed`, and exit 0, 3 and 4; `--tolerance` prints
/// `tolerance_source: cli` beside d0.
#[tokio::test]
async fn compare_verdicts_and_exit_codes() {
    let harness = AIPerfHarness::new().await;
    let pair = |a: &str, b: &str, extra: &str| {
        harness.run_no_server(&format!(
            "eval compare '{FIXTURES}/{a}' '{FIXTURES}/{b}' {extra}"
        ))
    };

    // within: identical A/A outcomes collapse both intervals onto 0.
    let within = pair("compare_within_a", "compare_within_b", "");
    assert_eq!(within.exit_code, 0, "within stderr: {}", within.stderr);
    assert!(
        within.stdout.contains("verdict: within"),
        "{}",
        within.stdout
    );
    assert!(
        within.stdout.contains("delta: +0.0000"),
        "{}",
        within.stdout
    );
    assert!(
        within.stdout.contains("resolution: ±0.0000"),
        "{}",
        within.stdout
    );
    assert!(
        within
            .stdout
            .contains("tolerance: 0.03 (tolerance_source: default)"),
        "{}",
        within.stdout
    );
    assert!(
        within.stdout.contains("d0: 0.03 (d0_source: default)"),
        "{}",
        within.stdout
    );
    assert!(
        within.stdout.contains("repetitions_needed:"),
        "{}",
        within.stdout
    );

    // outside: all-fail vs all-pass at k=1 (McNemar b=0, c=10).
    let outside = pair("compare_outside_a", "compare_outside_b", "");
    assert_eq!(outside.exit_code, 3, "outside stderr: {}", outside.stderr);
    assert!(
        outside.stdout.contains("verdict: outside"),
        "{}",
        outside.stdout
    );
    assert!(
        outside.stdout.contains("delta: +1.0000"),
        "{}",
        outside.stdout
    );
    assert!(
        outside.stdout.contains("test: mcnemar_exact p = 0.0020"),
        "{}",
        outside.stdout
    );
    assert!(outside.stdout.contains("flips:"), "{}", outside.stdout);
    assert!(
        outside.stdout.contains("fail_to_pass"),
        "{}",
        outside.stdout
    );

    // inconclusive: the primary interval straddles ±d0 (oracle-pinned).
    let inconclusive = pair("compare_inconclusive_a", "compare_inconclusive_b", "");
    assert_eq!(
        inconclusive.exit_code, 4,
        "inconclusive stderr: {}",
        inconclusive.stderr
    );
    assert!(
        inconclusive.stdout.contains("verdict: inconclusive"),
        "{}",
        inconclusive.stdout
    );
    assert!(
        inconclusive
            .stdout
            .contains("delta: +0.0833 (arm B minus arm A)"),
        "{}",
        inconclusive.stdout
    );
    assert!(
        inconclusive
            .stdout
            .contains("primary interval (wild-cluster bootstrap by repo): [-0.2500, 0.4167]"),
        "{}",
        inconclusive.stdout
    );
    assert!(
        inconclusive.stdout.contains("resolution: ±0.3333"),
        "{}",
        inconclusive.stdout
    );
    assert!(
        inconclusive
            .stdout
            .contains("test: sign_flip_permutation p = 0.6824"),
        "{}",
        inconclusive.stdout
    );
    assert!(
        inconclusive.stdout.contains("repetitions_needed: 422"),
        "{}",
        inconclusive.stdout
    );
    // Flips print on the inconclusive pair too (the oracle's G4 set has
    // astro__alpha-2 and sympy__sigma-1 fail→pass, django__delta-2
    // pass→fail).
    assert!(
        inconclusive
            .stdout
            .contains("- `astro__alpha-2`: fail_to_pass (0.0000 → 0.5000)"),
        "{}",
        inconclusive.stdout
    );
    assert!(
        inconclusive
            .stdout
            .contains("- `django__delta-2`: pass_to_fail (0.5000 → 0.0000)"),
        "{}",
        inconclusive.stdout
    );

    // --tolerance 0.5 evaluates against D instead of d0: the same pair is
    // within, and the output records tolerance_source: cli beside d0.
    let tolerant = pair(
        "compare_inconclusive_a",
        "compare_inconclusive_b",
        "--tolerance 0.5",
    );
    assert_eq!(
        tolerant.exit_code, 0,
        "tolerant stderr: {}",
        tolerant.stderr
    );
    assert!(
        tolerant
            .stdout
            .contains("tolerance: 0.5 (tolerance_source: cli)"),
        "{}",
        tolerant.stdout
    );
    assert!(
        tolerant.stdout.contains("d0: 0.03 (d0_source: default)"),
        "{}",
        tolerant.stdout
    );

    // The JSON form carries the same document.
    let json = pair("compare_within_a", "compare_within_b", "--format json");
    assert_eq!(json.exit_code, 0, "json stderr: {}", json.stderr);
    let document: Value = serde_json::from_str(json.stdout.trim()).unwrap();
    assert_eq!(document["schema"], "aiperf.eval.compare/1");
    assert_eq!(document["verdict"], "within");
    assert_eq!(document["tolerance_source"], "default");
    assert_eq!(document["d0"], 0.03);
    assert_eq!(document["tasks_compared"], 6);
}

/// Claim 3: an A/A pair of two mock-backed `eval run` echo runs compares
/// `within` (exit 0).
#[tokio::test]
async fn echo_aa_pair_compares_within() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("echo.yaml");
    fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice, then submit." }}
endpoint_profiles:
  echo: {{ urls: ["{}/v1"], model: "echo-model", streaming: true }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: 0.7, max_output_tokens: 128 }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let mut dirs = Vec::new();
    for name in ["aa_a", "aa_b"] {
        let run_dir = root.path().join(name);
        let result = harness.run_no_server_env(
            &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
            &[],
        );
        assert!(
            result.success(),
            "eval run {name} failed: {}",
            result.stderr
        );
        let plan: Value =
            serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
        assert!(
            plan.get("capture").is_none(),
            "absent capture is not serialized as null"
        );
        dirs.push(run_dir);
    }
    let result = harness.run_no_server(&format!(
        "eval compare '{}' '{}'",
        dirs[0].display(),
        dirs[1].display()
    ));
    assert_eq!(result.exit_code, 0, "A/A compare: {}", result.stderr);
    assert!(
        result.stdout.contains("verdict: within"),
        "{}",
        result.stdout
    );
    assert!(
        result.stdout.contains("(0 tasks compared)"),
        "echo tasks are unscored (verifier_not_applicable): {}",
        result.stdout
    );
}

/// Claim 4 (NEGATIVE): a comparability-key mismatch without `--allow-diff`
/// exits non-zero, prints the differing key field and prints no verdict.
#[tokio::test]
async fn comparability_mismatch_refuses_without_allow_diff() {
    let harness = AIPerfHarness::new().await;
    let refused = harness.run_no_server(&format!(
        "eval compare '{FIXTURES}/compare_mismatch_a' '{FIXTURES}/compare_mismatch_b'"
    ));
    assert_eq!(refused.exit_code, 1, "refused stderr: {}", refused.stderr);
    assert!(
        refused.stderr.contains("comparability-key mismatch"),
        "{}",
        refused.stderr
    );
    assert!(refused.stderr.contains("sampling"), "{}", refused.stderr);
    // The recorded comparability keys differ as well (sampling is in the
    // key preimage, so a real writer mints different keys for this pair).
    assert!(
        refused.stderr.contains("comparability_key"),
        "{}",
        refused.stderr
    );
    assert!(
        !refused.stdout.contains("verdict:"),
        "no verdict on a mismatch: {}",
        refused.stdout
    );

    // Waived (both the preimage field and the recorded key), the same pair
    // compares (both arms all-pass: within).
    let waived = harness.run_no_server(&format!(
        "eval compare '{FIXTURES}/compare_mismatch_a' '{FIXTURES}/compare_mismatch_b' --allow-diff sampling --allow-diff comparability_key"
    ));
    assert_eq!(waived.exit_code, 0, "waived stderr: {}", waived.stderr);
    assert!(
        waived.stdout.contains("verdict: within"),
        "{}",
        waived.stdout
    );
    assert!(
        waived
            .stdout
            .contains("comparability: waived (waived: sampling, comparability_key)"),
        "{}",
        waived.stdout
    );

    // An --allow-diff naming no comparability field is decided from the run
    // directory's own comparability keys, not from argv, so it is a runtime
    // failure (exit 1) reported through the ordinary `aiperf: <message>` line
    // — not a usage error.
    let unknown_field = harness.run_no_server(&format!(
        "eval compare '{FIXTURES}/compare_mismatch_a' '{FIXTURES}/compare_mismatch_b' --allow-diff bogus"
    ));
    assert_eq!(
        unknown_field.exit_code, 1,
        "unknown-field stderr: {}",
        unknown_field.stderr
    );
    assert!(
        unknown_field
            .stderr
            .contains("--allow-diff names an unknown comparability field"),
        "{}",
        unknown_field.stderr
    );
    assert!(
        !unknown_field.stderr.contains("usage:"),
        "a run-directory-decided failure is not a usage error: {}",
        unknown_field.stderr
    );
}

/// A comparison where nothing measurable ran in either arm (every trial
/// `not_run` on both sides) verdicts inconclusive with the shared kind named
/// and exits 4 — never `within`.
#[tokio::test]
async fn symmetric_total_failure_compares_inconclusive() {
    let harness = AIPerfHarness::new().await;
    let result = harness.run_no_server(&format!(
        "eval compare '{FIXTURES}/compare_norun_a' '{FIXTURES}/compare_norun_b'"
    ));
    assert_eq!(result.exit_code, 4, "stderr: {}", result.stderr);
    assert!(
        result.stdout.contains("verdict: inconclusive"),
        "{}",
        result.stdout
    );
    assert!(
        result.stdout.contains("nothing measurable ran"),
        "{}",
        result.stdout
    );
    assert!(
        result.stdout.contains("infrastructure_failed"),
        "{}",
        result.stdout
    );
}

/// Two suite runs with identical preimage fields but different recorded
/// comparability keys (each side minted under a different key domain) refuse
/// with exit 1 naming `comparability_key`; `--allow-diff comparability_key`
/// waives it.
#[tokio::test]
async fn recorded_key_mismatch_refuses_without_allow_diff() {
    let harness = AIPerfHarness::new().await;
    let refused = harness.run_no_server(&format!(
        "eval compare '{FIXTURES}/compare_keymismatch_a' '{FIXTURES}/compare_keymismatch_b'"
    ));
    assert_eq!(refused.exit_code, 1, "refused stderr: {}", refused.stderr);
    assert!(
        refused.stderr.contains("comparability_key"),
        "{}",
        refused.stderr
    );
    assert!(
        !refused.stdout.contains("verdict:"),
        "no verdict on a key mismatch: {}",
        refused.stdout
    );

    let waived = harness.run_no_server(&format!(
        "eval compare '{FIXTURES}/compare_keymismatch_a' '{FIXTURES}/compare_keymismatch_b' --allow-diff comparability_key"
    ));
    assert_eq!(waived.exit_code, 0, "waived stderr: {}", waived.stderr);
    assert!(
        waived
            .stdout
            .contains("comparability: waived (waived: comparability_key)"),
        "{}",
        waived.stdout
    );
}

/// Exercise signed-zero field projection through the real CLI, retaining the
/// independent recorded-key gate. New-plan producer coverage lives with the
/// scheduler; these copied archive fixtures isolate the reporting behavior.
#[tokio::test]
async fn signed_zero_fields_match_but_different_recorded_keys_still_need_a_waiver() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().unwrap();
    let mut dirs = Vec::new();
    for (name, temperature) in [("negative", -0.0), ("positive", 0.0)] {
        let parent = root.path().join(name);
        fs::create_dir(&parent).unwrap();
        let dir = copy_fixture("compare_keymismatch_a", &parent);
        let path = dir.join("plan.json");
        let mut plan: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        plan["config"]["agent"]["sampling"]["temperature"] = serde_json::json!(temperature);
        fs::write(&path, serde_json::to_vec_pretty(&plan).unwrap()).unwrap();
        dirs.push(dir);
    }
    let command = format!(
        "eval compare '{}' '{}'",
        dirs[0].display(),
        dirs[1].display()
    );
    let matched = harness.run_no_server(&format!("{command} --format json"));
    assert_eq!(matched.exit_code, 0, "{}", matched.stderr);
    let raw: Value = serde_json::from_str(matched.stdout.trim()).unwrap();
    assert_eq!(raw["comparability"]["status"], "matched");
    assert_eq!(raw["verdict"], "within");

    // A recorded key-version mismatch is never erased just because the
    // reader now considers the two sampling values equal.
    let old: Value = serde_json::from_slice(
        &fs::read(Path::new(FIXTURES).join("compare_keymismatch_b/plan.json")).unwrap(),
    )
    .unwrap();
    let path = dirs[0].join("plan.json");
    let mut plan: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    plan["comparability_key"] = old["comparability_key"].clone();
    fs::write(path, serde_json::to_vec_pretty(&plan).unwrap()).unwrap();
    let refused = harness.run_no_server(&command);
    assert_eq!(refused.exit_code, 1, "{}", refused.stderr);
    assert!(
        refused.stderr.contains("comparability_key"),
        "{}",
        refused.stderr
    );
    assert!(!refused.stderr.contains("sampling"), "{}", refused.stderr);
    assert!(!refused.stdout.contains("verdict:"), "{}", refused.stdout);
    let waived = harness.run_no_server(&format!(
        "{command} --allow-diff comparability_key --format json"
    ));
    assert_eq!(waived.exit_code, 0, "{}", waived.stderr);
    let raw: Value = serde_json::from_str(waived.stdout.trim()).unwrap();
    assert_eq!(raw["comparability"]["status"], "waived");
    assert_eq!(
        raw["comparability"]["waived_fields"],
        serde_json::json!(["comparability_key"])
    );
}

/// Share-safety canary.
#[tokio::test]
async fn share_safety_canary() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let dir_a = copy_fixture("canary_a", temp.path());
    let dir_b = copy_fixture("canary_b", temp.path());

    // The report's raw bytes carry no canary; the private task's keyed hash
    // appears in its row; the public ids print.
    let report = harness.run_no_server_env(
        &format!("eval report '{}'", dir_a.display()),
        &[("CANARY_SECRET_KEY_XQ42", "sk-canary-value-77")],
    );
    assert!(report.success(), "report failed: {}", report.stderr);
    let report_json = fs::read(dir_a.join("report.json")).unwrap();
    let report_md = fs::read(dir_a.join("report.md")).unwrap();
    assert_no_canaries(&report_json, "report.json");
    assert_no_canaries(&report_md, "report.md");
    let text = String::from_utf8_lossy(&report_json);
    assert!(
        text.contains(PRIVATE_TASK_HASH_A),
        "the private task's row: {text}"
    );
    assert!(
        text.contains(PRIVATE_REPO_HASH_A),
        "the private task's cluster: {text}"
    );
    assert!(
        text.contains("django__django-16379"),
        "public ids print: {text}"
    );
    assert!(
        text.contains("sympy__sympy-20590"),
        "public ids print: {text}"
    );

    // Re-running report prints the same hash (byte-equal documents; `eval
    // resume`'s suite plan keeps report_hash_key by construction).
    let first_json = report_json;
    let first_md = report_md;
    let rerun = harness.run_no_server(&format!("eval report '{}'", dir_a.display()));
    assert!(rerun.success(), "re-report failed: {}", rerun.stderr);
    assert_eq!(fs::read(dir_a.join("report.json")).unwrap(), first_json);
    assert_eq!(fs::read(dir_a.join("report.md")).unwrap(), first_md);

    // The two-directory compare (different keys) pairs the private task on
    // the raw id and prints DIR_A's hash, in text and JSON.
    for format in ["text", "json"] {
        let compare = harness.run_no_server_env(
            &format!(
                "eval compare '{}' '{}' --format {format}",
                dir_a.display(),
                dir_b.display()
            ),
            &[("CANARY_SECRET_KEY_XQ42", "sk-canary-value-77")],
        );
        // Four tasks with two ±1 flips cannot resolve ±0.03 (the
        // oracle-pinned bootstrap interval is [-1, 1]): the honest verdict
        // here is inconclusive. Claim 5 pins the canary behavior, not a
        // verdict.
        assert_eq!(
            compare.exit_code, 4,
            "compare ({format}): {}",
            compare.stderr
        );
        assert_no_canaries(compare.stdout.as_bytes(), "compare stdout");
        assert!(
            compare.stdout.contains(PRIVATE_TASK_HASH_A),
            "the private task's flip line ({format}): {}",
            compare.stdout
        );
        for hash_b in [PRIVATE_TASK_HASH_B, PRIVATE_REPO_HASH_B] {
            assert!(
                !compare.stdout.contains(hash_b),
                "DIR_B's keyed hash {hash_b} leaked into the {format} compare: {}",
                compare.stdout
            );
        }
        assert!(
            compare.stdout.contains("django__django-15815"),
            "{}",
            compare.stdout
        );
    }
    let compare = harness.run_no_server(&format!(
        "eval compare '{}' '{}'",
        dir_a.display(),
        dir_b.display()
    ));
    assert!(
        compare.stdout.contains("verdict: inconclusive"),
        "{}",
        compare.stdout
    );
    assert!(
        compare.stdout.contains("repetitions_needed: unreachable"),
        "between-task variance dominates at N=4: {}",
        compare.stdout
    );
    // The private task's flip is pass_to_fail under A's hash; the public
    // django__django-15815 flip is fail_to_pass.
    assert!(
        compare.stdout.contains(&format!(
            "- `{PRIVATE_TASK_HASH_A}`: pass_to_fail (1.0000 → 0.0000)"
        )),
        "{}",
        compare.stdout
    );
    assert!(
        compare
            .stdout
            .contains("- `django__django-15815`: fail_to_pass (0.0000 → 1.0000)"),
        "{}",
        compare.stdout
    );
}

/// Resume keeps `report_hash_key`: a completed suite resumes as a no-op, and the report's keyed
/// hashes are byte-stable across report → resume → report. Runs over the
/// in-memory fake container runtime (the suite e2e family's feature gate).
#[cfg(all(target_os = "linux", feature = "fake-container-runtime"))]
mod resume_hash {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    use aiperf_mock_server::MockServerConfig;
    use serde_json::{Value, json};

    use crate::common::AIPerfHarness;
    use crate::git_fixture::git;

    const FAKE_ENV: &str = "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME";

    fn commit_all(repository: &Path) -> String {
        git(repository, &["add", "-A"]);
        git(repository, &["commit", "--quiet", "-m", "fixture"]);
        git(repository, &["rev-parse", "HEAD"])
    }

    fn write(path: &Path, contents: &str) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }

    /// A two-member fixture: the fake image starts with `answer.txt = 41`
    /// and both verifiers expect 42, which the scripted agent writes.
    struct Fixture {
        root: tempfile::TempDir,
        tasks: PathBuf,
        lock: PathBuf,
    }

    impl Fixture {
        fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let tasks = root.path().join("tasks");
            fs::create_dir(&tasks).unwrap();
            git(&tasks, &["init", "--quiet", "--object-format=sha1"]);
            for name in ["alpha", "beta"] {
                let task = tasks.join("tasks").join(name);
                write(
                    &task.join("task.toml"),
                    &format!(
                        "schema_version = \"1.0\"\n[task]\nname = \"aiperf/s7a-{name}\"\n\
                         description = \"Synthetic resume-hash member, not benchmark content\"\n\
                         [environment]\nworkdir = \"/testbed\"\nnetwork = \"no-network\"\n\
                         [agent]\ntimeout_sec = 300.0\n[verifier]\ntimeout_sec = 120.0\n"
                    ),
                );
                write(
                    &task.join("instruction.md"),
                    "Make /testbed/answer.txt hold the answer.",
                );
                write(
                    &task.join("environment/Dockerfile"),
                    "FROM alpine:3.20\nWORKDIR /testbed\n",
                );
                write(
                    &task.join("environment/fake-image.json"),
                    &json!({ "task": name, "files": { "answer.txt": "41" } }).to_string(),
                );
                write(&task.join("tests/test.sh"), "#!/bin/sh\nexit 0\n");
                write(
                    &task.join("tests/fake-expect.json"),
                    &json!({ "answer.txt": "42" }).to_string(),
                );
            }
            let commit = commit_all(&tasks);
            let registry = root.path().join("registry");
            fs::create_dir(&registry).unwrap();
            git(&registry, &["init", "--quiet", "--object-format=sha1"]);
            let members: Vec<Value> = ["alpha", "beta"]
                .iter()
                .map(|name| {
                    json!({ "name": name, "git_url": "https://example.invalid/s7a-tasks.git", "git_commit_id": commit, "path": format!("tasks/{name}") })
                })
                .collect();
            write(
                &registry.join("registry.json"),
                &json!([{ "name": "s7a", "version": "1.0", "description": "resume-hash fixture", "tasks": members }])
                    .to_string(),
            );
            let registry_revision = commit_all(&registry);
            let lock = root.path().join("s7a.lock.json");
            // `eval dataset lock` is the acquire-only route.
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .current_dir(root.path())
            .args(["eval", "dataset", "lock", "-o"])
            .arg(&lock)
            .arg("--repository")
            .arg(format!(
                "https://example.invalid/s7a-tasks.git={}",
                tasks.display()
            ))
            .args([
                "--max-source-bytes",
                "1048576",
                "--max-source-entries",
                "100",
                "--harbor-dataset",
                "s7a@1.0",
                "--registry-url",
                "https://example.invalid/s7a-registry.git",
                "--registry-revision",
                &registry_revision,
                "--registry-repository",
            ])
            .arg(&registry)
            .output()
            .unwrap();
            assert!(
                output.status.success(),
                "lock creation: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            Self { root, tasks, lock }
        }
    }

    /// report -> resume -> report leaves the shareable report byte-equal,
    /// so the keyed hashes print identically (the key lives only in
    /// plan.json, which resume keeps).
    #[tokio::test]
    async fn resume_keeps_the_report_hash_stable() {
        let fixture = Fixture::new();
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 2,
            no_tokenizer: true,
            chat_bash_script: true,
            chat_bash_script_commands: vec!["write answer.txt 42".to_owned()],
            ..MockServerConfig::default()
        })
        .await;
        let config = fixture.root.path().join("eval.yaml");
        write(
            &config,
            &format!(
                r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "https://example.invalid/s7a-tasks.git": "{tasks}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha, beta]
endpoint_profiles:
  arm: {{ urls: ["{url}/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 8, wall_time_seconds: 120 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 64 }}
sandbox: {{ verifier_egress: none }}
run:
  seed: 7
  retry: {{ max_trials: 2 }}
  concurrency: {{ trials: 1 }}
"#,
                lock = fixture.lock.display(),
                tasks = fixture.tasks.display(),
                url = harness.mock.url,
            ),
        );
        let faults = fixture.root.path().join("faults.json");
        fs::write(&faults, json!({ "faults": [] }).to_string()).unwrap();
        let run_dir = fixture.root.path().join("run");
        let run = harness.run_no_server_env(
            &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
            &[(FAKE_ENV, faults.to_str().unwrap())],
        );
        assert!(run.success(), "eval run: {}", run.stderr);

        let report = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
        assert!(report.success(), "report: {}", report.stderr);
        let first = fs::read(run_dir.join("report.json")).unwrap();
        let first_text = String::from_utf8_lossy(&first);
        // The lock carries no public marking, so the members print as keyed
        // hashes, never their raw names.
        assert!(
            !first_text.contains("\"alpha\"") && !first_text.contains("\"beta\""),
            "raw private member names render: {first_text}"
        );
        let markdown = fs::read_to_string(run_dir.join("report.md")).unwrap();
        assert!(!markdown.contains("alpha"), "markdown: {markdown}");

        let resume = harness.run_no_server(&format!("eval resume '{}'", run_dir.display()));
        assert!(resume.success(), "resume: {}", resume.stderr);
        let report2 = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
        assert!(report2.success(), "re-report: {}", report2.stderr);
        assert_eq!(
            fs::read(run_dir.join("report.json")).unwrap(),
            first,
            "resume changed the shareable report (the hash key must survive)"
        );
    }
}
