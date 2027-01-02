// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval export --format harbor` end-to-end:
//!
//! 1. The Harbor-format export of a fixture run parses with the pinned
//!    DTO reader (`eval/src/harbor_format.rs`): the per-profile job
//!    `result.json` through `read_job_result` and every trial's
//!    `result.json` through `read_trial_result`. Every directory also
//!    carries its `config.json` sidecar (Harbor's job-dir marker and the
//!    trial's pinned HarborTrialConfig — exactly the config the sibling
//!    `result.json` embeds), and every trial directory carries the
//!    `lock.json` `harbor upload` requires, validated here under the pinned
//!    upload path's own rules (the pinned `HarborTrialLock` shape and the
//!    `sha256:<64 lowercase hex>` task digest).
//! 2. A fixture run seeded with a secret canary in the endpoint environment
//!    and a private host path in task metadata: the raw bytes of every
//!    exported file contain neither; a private task identity makes
//!    `eval export --format harbor` exit non-zero with a stable code (5) and
//!    write nothing.
//! 3. `exception_info` holds stable codes only; unverified rewards are
//!    absent, never 0.
//! 4. NEGATIVE: the report bytes are unchanged by export.

#![cfg(unix)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::common::AIPerfHarness;

/// The committed fixture root.
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/eval_export_harbor");

/// The canaries: the fixture plan's endpoint URL host, model name,
/// `api_key_env` variable name AND the secret value (set on the export
/// process's environment, the only place a credential value ever lives), and
/// the private host path in the task metadata (the plan's dataset block and
/// the trial document's extra).
const CANARIES: [&str; 5] = [
    "canary-x7k9.internal.example",
    "canary-model-zx88-ultra",
    "CANARY_EXPORT_KEY_ZX88",
    "sk-canary-export-77",
    "/home/canary-vault-zx88/private-task",
];

/// The stable exit code for the private-identity refusal.
const EXIT_PRIVATE_IDENTITY: i32 = 5;

/// Copies a fixture run directory into a fresh temporary directory (the
/// export's default output lives inside the run directory, so the test never
/// mutates the committed fixture).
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

/// Snapshot every regular file under `root` as relative-path -> bytes.
fn snapshot_tree(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    let mut snapshot = BTreeMap::new();
    let mut pending = vec![root.to_owned()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else {
                snapshot.insert(
                    path.strip_prefix(root).unwrap().to_owned(),
                    fs::read(&path).unwrap(),
                );
            }
        }
    }
    snapshot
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

/// Runs `eval export --format harbor` on the `basic` fixture copy with the
/// secret value canary set in the process environment (the only place a
/// credential value ever lives), and returns the run directory, the parsed
/// stdout summary and the stderr text.
fn export_basic(harness: &AIPerfHarness, parent: &Path) -> (PathBuf, Value, String) {
    let run_dir = copy_fixture("basic", parent);
    let export = harness.run_no_server_env(
        &format!("eval export '{}' --format harbor", run_dir.display()),
        &[("CANARY_EXPORT_KEY_ZX88", "sk-canary-export-77")],
    );
    assert!(export.success(), "eval export failed: {}", export.stderr);
    assert!(
        export.stderr.contains("Public:"),
        "the Public label prints on stderr: {}",
        export.stderr
    );
    let summary: Value = serde_json::from_str(export.stdout.trim()).unwrap();
    (run_dir, summary, export.stderr)
}

/// Every exported file parses with the pinned DTO readers, and the raw bytes
/// of every exported file carry none of the seeded canaries — while the public
/// task ids are the projection's identities.
#[tokio::test]
async fn harbor_export_parses_with_the_pinned_readers_and_carries_no_canary() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let (run_dir, summary, stderr) = export_basic(&harness, temp.path());

    assert_eq!(summary["schema_version"], json!("aiperf.eval.export/1"));
    assert_eq!(summary["format"], json!("harbor"));
    // The success path's own output carries no canary either (the summary
    // names only the output path and counts; the label is fixed text).
    assert_no_canaries(stderr.as_bytes(), "the success path's stderr");
    assert_no_canaries(
        serde_json::to_string(&summary).unwrap().as_bytes(),
        "the success path's stdout summary",
    );
    let root = run_dir.join("exports").join("harbor");
    assert_eq!(
        summary["output"].as_str().unwrap(),
        root.to_str().unwrap(),
        "the default output is DIR/exports/harbor/"
    );
    assert_eq!(summary["jobs"], json!(1));
    assert_eq!(summary["trials"], json!(6), "the planned trial set");
    assert_eq!(summary["completed_trials"], json!(5), "the executed trials");
    assert_eq!(summary["pending_trials"], json!(1), "the never-run task");
    assert_eq!(summary["errored_trials"], json!(3));

    // Job level: the job document parses with the pinned reader,
    // with Harbor's on-disk rule held (no trial_results in a job file).
    let job_bytes = fs::read(root.join("bf16").join("result.json")).unwrap();
    assert_no_canaries(&job_bytes, "the job result");
    let job_text = String::from_utf8_lossy(&job_bytes);
    assert!(
        !job_text.contains("trial_results"),
        "a job file never embeds trial_results (Harbor's on-disk rule)"
    );
    let job = aiperf_eval::model::core::harbor_format::read_job_result(job_bytes.as_slice())
        .expect("the job result parses with the pinned reader");
    assert_eq!(job.n_total_trials, 6);
    // Five trials executed; the sixth task never ran, so it stays pending
    // and writes no trial document.
    assert_eq!(job.stats.n_completed_trials, 5);
    assert_eq!(job.stats.n_pending_trials, 1);
    assert_eq!(
        job.stats.evals["aiperf__adhoc"].reward_stats["reward"]["1.0"],
        vec!["django__django-16379__rep-0".to_owned()]
    );

    // The job-level `config.json` is Harbor's job-dir marker: it parses as
    // JSON, names the profile as the job name, and lists the run's six
    // public task members (the pinned-field round-trip is the export
    // crate's unit contract).
    let job_config_bytes = fs::read(root.join("bf16").join("config.json")).unwrap();
    assert_no_canaries(&job_config_bytes, "the job config");
    let job_config: Value =
        serde_json::from_slice(&job_config_bytes).expect("the job config parses as JSON");
    assert_eq!(job_config["job_name"], json!("bf16"));
    assert_eq!(
        job_config["tasks"].as_array().unwrap().len(),
        6,
        "the job config lists the run's public task members"
    );

    // Trial level: every trial document parses with the pinned
    // trial reader; the public task ids are the projection's identities.
    // Each trial directory's standalone `config.json` is exactly the pinned
    // HarborTrialConfig the sibling `result.json` embeds (Harbor's trial
    // directory layout: the viewer scanner and the upload archive read the
    // file).
    for task in [
        "django__django-16379",
        "django__django-15815",
        "sympy__sympy-20590",
        "scikit-learn__scikit-learn-14710",
        "astropy__astropy-12907",
    ] {
        let directory = root.join("bf16").join(format!("{task}__rep-0"));
        let path = directory.join("result.json");
        let bytes =
            fs::read(&path).unwrap_or_else(|error| panic!("read {}: {error}", path.display()));
        assert_no_canaries(&bytes, &format!("{}'s trial result", path.display()));
        let trial = aiperf_eval::model::core::harbor_format::read_trial_result(bytes.as_slice())
            .unwrap_or_else(|error| {
                panic!("{} parses with the pinned reader: {error}", path.display())
            });
        assert_eq!(trial.task_name, task);
        let config_path = directory.join("config.json");
        let config_bytes = fs::read(&config_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", config_path.display()));
        assert_no_canaries(
            &config_bytes,
            &format!("{}'s trial config", config_path.display()),
        );
        let config: aiperf_eval::model::core::harbor_format::HarborTrialConfig =
            serde_json::from_slice(&config_bytes).unwrap_or_else(|error| {
                panic!(
                    "{} parses as the pinned HarborTrialConfig: {error}",
                    config_path.display()
                )
            });
        assert_eq!(
            config, trial.config,
            "the standalone config.json is the pinned config the result embeds"
        );

        // The per-trial `lock.json` `harbor upload` requires, validated under
        // the pinned upload path's own rules (`_read_trial_lock_for_upload`;
        // the `TrialLock` / `TaskLock` shape and `_validate_digest` format
        // rule): required
        // blocks present, the package type literal, the recorded
        // `sha256:<64 lowercase hex>` content digest matching the trial
        // result's `task_checksum`, and the recorded verify topology.
        let lock_path = directory.join("lock.json");
        let lock_bytes = fs::read(&lock_path)
            .unwrap_or_else(|error| panic!("read {}: {error}", lock_path.display()));
        assert_no_canaries(&lock_bytes, &format!("{}'s lock", lock_path.display()));
        let lock: Value = serde_json::from_slice(&lock_bytes)
            .unwrap_or_else(|error| panic!("{} parses as JSON: {error}", lock_path.display()));
        for key in ["task", "agent", "environment", "verifier"] {
            assert!(
                lock.get(key).is_some_and(Value::is_object),
                "the pinned HarborTrialLock requires {key}"
            );
        }
        assert_eq!(lock["schema_version"], json!(2));
        assert_eq!(lock["task"]["name"], json!(task));
        assert_eq!(lock["task"]["type"], json!("package"));
        let digest = lock["task"]["digest"].as_str().expect("task.digest");
        assert_eq!(
            digest,
            format!("sha256:{}", trial.task_checksum),
            "the lock's content digest is the recorded member digest"
        );
        let hex = digest.strip_prefix("sha256:").unwrap();
        assert!(
            hex.len() == 64
                && hex
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f')),
            "the pinned _validate_digest format"
        );
        assert_eq!(
            lock["verifier"]["environment_mode"],
            json!("separate"),
            "the fixture verifies `fresh` (separate)"
        );
    }

    // The raw bytes of EVERY exported file — walked,
    // not enumerated by hand. The tree holds every job and trial document:
    // the job's config.json + result.json and each executed trial's
    // config.json + result.json + lock.json. The never-run task is pending
    // and writes no trial directory.
    let tree = snapshot_tree(&root);
    assert_eq!(
        tree.len(),
        17,
        "one job config.json and result.json plus five executed trials' config.json, result.json and lock.json documents"
    );
    assert!(
        !root.join("bf16/psf__requests-1969__rep-0").exists(),
        "a pending trial writes no trial directory"
    );
    for (path, bytes) in &tree {
        assert_no_canaries(bytes, &path.display().to_string());
        assert!(
            !path.to_string_lossy().contains("trajectory"),
            "no agent/trajectory.json is exported: {}",
            path.display()
        );
    }
}

/// `exception_info` holds stable codes only (empty diagnostics), and
/// unverified rewards are absent — never a fabricated 0.
#[tokio::test]
async fn harbor_export_stable_codes_and_verified_rewards_only() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let (run_dir, _, _) = export_basic(&harness, temp.path());
    let jobs = run_dir.join("exports").join("harbor").join("bf16");

    // Scored rows carry the verified reward — including a genuine verified 0.
    for (task, reward) in [("django__django-16379", 1.0), ("django__django-15815", 0.0)] {
        let trial = aiperf_eval::model::core::harbor_format::read_trial_result(
            fs::read(jobs.join(format!("{task}__rep-0")).join("result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        let rewards = trial
            .verifier_result
            .and_then(|result| result.rewards)
            .expect("a scored trial carries its verified reward");
        assert_eq!(rewards["reward"].get(), reward, "{task}'s verified reward");
        assert!(
            trial.exception_info.is_none(),
            "a scored trial has no exception"
        );
    }

    // Non-scored rows carry the stable classification code with empty
    // diagnostics, and no verifier result at all.
    for (task, code) in [
        ("sympy__sympy-20590", "cancelled"),
        ("scikit-learn__scikit-learn-14710", "container_lost"),
        ("astropy__astropy-12907", "no_verifier_input"),
    ] {
        let trial = aiperf_eval::model::core::harbor_format::read_trial_result(
            fs::read(jobs.join(format!("{task}__rep-0")).join("result.json"))
                .unwrap()
                .as_slice(),
        )
        .unwrap();
        assert!(
            trial.verifier_result.is_none(),
            "{task} carries no verifier result (absent, never 0)"
        );
        let exception = trial.exception_info.expect("the exception evidence");
        assert_eq!(exception.exception_type, code, "{task}'s stable code");
        assert!(exception.exception_message.is_empty(), "no diagnostics");
        assert!(exception.exception_traceback.is_empty(), "no diagnostics");
    }
}

/// A private task identity makes
/// `eval export --format harbor` exit with the stable code and write
/// nothing; the refusal output names no private id and no canary.
#[tokio::test]
async fn harbor_export_refuses_a_private_task_identity() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let run_dir = copy_fixture("private", temp.path());
    let before = snapshot_tree(&run_dir);

    let export = harness.run_no_server_env(
        &format!(
            "eval export '{}' --format harbor -o '{}'",
            run_dir.display(),
            temp.path().join("out").display()
        ),
        &[("CANARY_EXPORT_KEY_ZX88", "sk-canary-export-77")],
    );
    assert_eq!(
        export.exit_code, EXIT_PRIVATE_IDENTITY,
        "the private-identity refusal exits with the stable code: {}",
        export.stderr
    );
    assert!(
        export.stderr.contains("private task identities (count: 1)"),
        "the refusal names only the count: {}",
        export.stderr
    );
    assert!(
        !export.stderr.contains("acme__secretproj") && !export.stdout.contains("acme__secretproj"),
        "the refusal never names the private id"
    );
    assert_no_canaries(export.stderr.as_bytes(), "the refusal's stderr");
    assert_no_canaries(export.stdout.as_bytes(), "the refusal's stdout");
    assert!(
        !temp.path().join("out").exists(),
        "the refused export wrote nothing to -o"
    );
    assert_eq!(
        before,
        snapshot_tree(&run_dir),
        "the refused export left the run directory byte-unchanged"
    );
}

/// Usage discipline: a bad `--format` spelling exits 2 (clap's usage code)
/// with the usage text on stderr, and `--help` prints to stdout with exit 0 —
/// the eval command family's shared convention (`report`/`compare`).
#[tokio::test]
async fn harbor_export_usage_errors_exit_2_and_help_exits_0() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let run_dir = copy_fixture("basic", temp.path());

    let usage = harness.run_no_server(&format!(
        "eval export '{}' --format bogus",
        run_dir.display()
    ));
    assert_eq!(
        usage.exit_code, 2,
        "a bad --format is a usage error: {}",
        usage.stderr
    );
    assert!(
        usage.stderr.contains("[possible values:") || usage.stderr.contains("invalid value"),
        "the usage error names the vocabulary: {}",
        usage.stderr
    );

    let help = harness.run_no_server("eval export --help");
    assert_eq!(help.exit_code, 0, "--help exits 0: {}", help.stderr);
    assert!(
        help.stdout.contains("--format"),
        "the help prints to stdout: {}",
        help.stdout
    );
}

/// NEGATIVE: the report bytes are unchanged by export, and the
/// only new paths are the export tree itself.
#[tokio::test]
async fn harbor_export_leaves_the_report_bytes_unchanged() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let run_dir = copy_fixture("basic", temp.path());

    let report = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
    assert!(report.success(), "eval report failed: {}", report.stderr);
    let report_json = fs::read(run_dir.join("report.json")).unwrap();
    let report_md = fs::read(run_dir.join("report.md")).unwrap();
    let before = snapshot_tree(&run_dir);

    let export = harness.run_no_server(&format!(
        "eval export '{}' --format harbor",
        run_dir.display()
    ));
    assert!(export.success(), "eval export failed: {}", export.stderr);

    assert_eq!(
        fs::read(run_dir.join("report.json")).unwrap(),
        report_json,
        "report.json is byte-unchanged by export"
    );
    assert_eq!(
        fs::read(run_dir.join("report.md")).unwrap(),
        report_md,
        "report.md is byte-unchanged by export"
    );
    let after = snapshot_tree(&run_dir);
    for (path, bytes) in &before {
        assert_eq!(
            after.get(path),
            Some(bytes),
            "export rewrote {}",
            path.display()
        );
    }
    let added: Vec<&PathBuf> = after
        .keys()
        .filter(|path| !before.contains_key(*path))
        .collect();
    assert!(
        added
            .iter()
            .all(|path| path.starts_with(Path::new("exports").join("harbor"))),
        "the only new files are the export tree: {added:?}"
    );
    assert_eq!(
        added.len(),
        17,
        "the export adds one job config.json and result.json plus five executed trials' config.json, result.json and lock.json documents"
    );
}
