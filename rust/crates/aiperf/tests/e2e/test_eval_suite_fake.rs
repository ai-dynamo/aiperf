// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval run` + `aiperf eval resume` over a Harbor suite on the
//! in-memory fake container runtime: the real CLI, lock re-acquisition, scheduler, journal and endpoint
//! agent sessions against the mock server's scripted `bash` calls; only the
//! container provider is the fake (`AIPERF_EVAL_FAKE_CONTAINER_RUNTIME`).
//! Every assertion reads the raw run directory: `journal.jsonl`,
//! `records/<profile>.jsonl` and `results.jsonl`.
//!
//! The fixture members are synthetic: the fake image starts with
//! `answer.txt = 41` and each member's verifier expects a value; the
//! scripted agent writes `answer.txt = 42` (the fake's `write` command), so
//! `alpha` and `gamma` pass and `beta` (expects 0) fails.
//!
//! Harbor parity has no fixed member-count ceiling: a selection above
//! 10,000 names reaches acquisition without creating a run prematurely.

#![cfg(all(target_os = "linux", feature = "fake-container-runtime"))]

use crate::git_fixture::git;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use aiperf_mock_server::MockServerConfig;
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

mod dashboard;
mod hs11_retry;
mod provider_install;
mod provider_web;

const TASK_URL: &str = "https://example.invalid/s6a-tasks.git";
const REGISTRY_URL: &str = "https://example.invalid/s6a-registry.git";
const FAKE_ENV: &str = "AIPERF_EVAL_FAKE_CONTAINER_RUNTIME";
const COMMAND: &str = "write answer.txt 42";
/// Member name -> the value its verifier expects in `answer.txt`.
const MEMBERS: [(&str, &str); 3] = [("alpha", "42"), ("beta", "0"), ("gamma", "42")];
const PROFILES: [&str; 2] = ["a", "b"];
fn commit_all(repository: &Path) -> String {
    git(repository, &["add", "-A"]);
    git(
        repository,
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "suite fake-runtime fixture",
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

fn write(path: &Path, contents: &str) {
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(path, contents).unwrap();
}

/// The fixture: a task repository with three synthetic members, a registry
/// naming them, and a lock created through the landed acquire-only path.
struct Fixture {
    root: tempfile::TempDir,
    tasks: PathBuf,
    lock: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        Self::with_environment("network = \"no-network\"\n")
    }

    fn with_environment(environment: &str) -> Self {
        Self::with_environments([environment; 3])
    }

    fn with_environments(environments: [&str; 3]) -> Self {
        Self::with_members(environments, MEMBERS.map(|(name, _)| (name, name)))
    }

    fn with_members(environments: [&str; 3], members: [(&str, &str); 3]) -> Self {
        Self::with_members_and_verifier(environments, members, false)
    }

    fn with_split_verifier() -> Self {
        Self::with_members_and_verifier(
            ["network = \"no-network\"\n"; 3],
            MEMBERS.map(|(name, _)| (name, name)),
            true,
        )
    }

    fn with_members_and_verifier(
        environments: [&str; 3],
        members: [(&str, &str); 3],
        separate_verifier: bool,
    ) -> Self {
        let root = tempfile::tempdir().unwrap();
        let tasks = root.path().join("tasks");
        fs::create_dir(&tasks).unwrap();
        git(&tasks, &["init", "--quiet", "--object-format=sha1"]);
        for ((name, expected), environment) in MEMBERS.into_iter().zip(environments) {
            let task = tasks.join("tasks").join(name);
            let verifier_environment = if separate_verifier {
                "[verifier.environment]\nnetwork = \"no-network\"\nworkdir = \"/verifier\"\n"
            } else {
                ""
            };
            write(
                &task.join("task.toml"),
                &format!(
                    "schema_version = \"1.0\"\n[task]\nname = \"aiperf/s6a-{name}\"\n\
                     description = \"Synthetic fake-runtime member, not benchmark content\"\n\
                     [environment]\nworkdir = \"/testbed\"\ncpus = 1\nmemory_mb = 256\n{environment}\
                     [agent]\ntimeout_sec = 300.0\n[verifier]\ntimeout_sec = 120.0\n{verifier_environment}"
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
                &json!({ "answer.txt": expected }).to_string(),
            );
        }
        let commit = commit_all(&tasks);
        let registry = root.path().join("registry");
        fs::create_dir(&registry).unwrap();
        git(&registry, &["init", "--quiet", "--object-format=sha1"]);
        let members: Vec<Value> = members
            .iter()
            .map(|(name, path)| {
                json!({ "name": name, "git_url": TASK_URL, "git_commit_id": commit, "path": format!("tasks/{path}") })
            })
            .collect();
        write(
            &registry.join("registry.json"),
            &json!([{ "name": "s6a", "version": "1.0", "description": "suite fake-runtime fixture", "tasks": members }])
                .to_string(),
        );
        let registry_revision = commit_all(&registry);
        let lock = root.path().join("s6a.lock.json");
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .current_dir(root.path())
        .args(["eval", "dataset", "lock", "-o"])
        .arg(&lock)
        .arg("--repository")
        .arg(format!("{TASK_URL}={}", tasks.display()))
        .args([
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--harbor-dataset",
            "s6a@1.0",
            "--registry-url",
            REGISTRY_URL,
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

    fn config(&self, mock_url: &str, trials: u32) -> PathBuf {
        let path = self.root.path().join(format!("eval-{trials}.yaml"));
        let profiles: String = PROFILES
            .iter()
            .map(|id| {
                format!(
                    "  {id}: {{ urls: [\"{mock_url}/v1\"], model: \"fixture-model\", streaming: true }}\n"
                )
            })
            .collect();
        write(
            &path,
            &format!(
                r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  repositories: {{ "{TASK_URL}": "{tasks}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha, beta, gamma]
endpoint_profiles:
{profiles}agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 8, wall_time_seconds: 120 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 64 }}
sandbox: {{ verifier_egress: none }}
run:
  seed: 7
  retry: {{ max_trials: 3 }}
  concurrency: {{ trials: {trials} }}
"#,
                lock = self.lock.display(),
                tasks = self.tasks.display(),
            ),
        );
        path
    }

    fn script(&self, name: &str, script: &Value) -> PathBuf {
        let path = self.root.path().join(name);
        fs::write(&path, script.to_string()).unwrap();
        path
    }
}

async fn mock() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_bash_script: true,
        chat_bash_script_commands: vec![COMMAND.to_owned()],
        ..MockServerConfig::default()
    })
    .await
}

/// The raw journal's events (`event` objects), in file order.
fn journal(run_dir: &Path) -> Vec<Value> {
    fs::read_to_string(run_dir.join("journal.jsonl"))
        .unwrap()
        .lines()
        .map(|line| {
            serde_json::from_str::<Value>(line).expect("a complete journal line")["event"].clone()
        })
        .collect()
}

fn of_kind<'a>(events: &'a [Value], kind: &str) -> Vec<&'a Value> {
    events
        .iter()
        .filter(|event| event["kind"] == kind)
        .collect()
}

fn key_directory(key: &Value) -> String {
    format!(
        "trials/{}/{}/rep-{}/trial-{}",
        key["repetition"]["endpoint_profile_id"].as_str().unwrap(),
        key["repetition"]["task_id"].as_str().unwrap(),
        key["repetition"]["repetition_index"],
        key["trial_index"]
    )
}

/// Every journaled trial's raw `records.jsonl` rows, augmented, once each,
/// in journal order: what `records/<profile>.jsonl` must hold verbatim.
fn expected_records(run_dir: &Path, profile: &str) -> Vec<String> {
    let events = journal(run_dir);
    let mut seen = std::collections::BTreeSet::new();
    let mut rows = Vec::new();
    for finished in of_kind(&events, "trial_finished") {
        let key = &finished["key"];
        if key["repetition"]["endpoint_profile_id"] != profile || !seen.insert(key.to_string()) {
            continue;
        }
        let Ok(raw) = fs::read_to_string(run_dir.join(key_directory(key)).join("records.jsonl"))
        else {
            continue;
        };
        for line in raw.lines() {
            let mut row: Value = serde_json::from_str(line).unwrap();
            let object = row.as_object_mut().unwrap();
            let agent_path = object
                .get("x_correlation_id")
                .cloned()
                .unwrap_or(Value::Null);
            object.insert("task_id".to_owned(), key["repetition"]["task_id"].clone());
            object.insert(
                "repetition_index".to_owned(),
                key["repetition"]["repetition_index"].clone(),
            );
            object.insert("trial_index".to_owned(), key["trial_index"].clone());
            object.insert("agent_path".to_owned(), agent_path);
            rows.push(serde_json::to_string(&row).unwrap());
        }
    }
    rows
}

fn results(run_dir: &Path) -> Vec<Value> {
    fs::read_to_string(run_dir.join("results.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn assert_final_artifacts(run_dir: &Path) {
    let rows = results(run_dir);
    assert_eq!(rows.len(), MEMBERS.len() * PROFILES.len());
    let expected: BTreeMap<&str, f64> = [("alpha", 1.0), ("beta", 0.0), ("gamma", 1.0)].into();
    for row in &rows {
        let task = row["task_id"].as_str().unwrap();
        assert_eq!(row["status"], "finished", "{row}");
        assert_eq!(row["classification"]["kind"], "scored", "{row}");
        assert_eq!(row["reward"], json!(expected[task]), "{row}");
        assert!(row.get("trial_index").is_none(), "outcomes only: {row}");
    }
    for profile in PROFILES {
        let actual: Vec<String> =
            fs::read_to_string(run_dir.join(format!("records/{profile}.jsonl")))
                .unwrap()
                .lines()
                .map(str::to_owned)
                .collect();
        let expected = expected_records(run_dir, profile);
        assert!(!actual.is_empty(), "profile {profile} has records");
        assert_eq!(
            actual, expected,
            "records/{profile}.jsonl (raw line comparison)"
        );
        let unique: std::collections::BTreeSet<_> = actual.iter().collect();
        assert_eq!(unique.len(), actual.len(), "no record duplicated");
    }
    let events = journal(run_dir);
    assert_eq!(events.first().unwrap()["kind"], "opened");
    assert_eq!(
        events.last().unwrap(),
        &json!({ "kind": "closed", "complete": true })
    );
    // The fixed-width console recording lands beside the report.
    let console_txt = fs::read_to_string(run_dir.join("eval_export_console.txt")).unwrap();
    assert!(console_txt.contains("Profile a"), "{console_txt}");
    assert!(console_txt.contains("Profile b"), "{console_txt}");
}

/// `eval run` over a three-member, two-profile suite: every trial scored,
/// a verifier fault on `gamma` (profile `a`'s first) reruns Verify only on
/// the same trial, and the derived artifacts match the raw journal.
/// The run log exists whatever the console verbosity: the log file is bound by
/// the engine's run-directory hook, not by an `info` event a filter can drop.
#[tokio::test]
async fn eval_run_writes_the_run_log_at_error_verbosity() {
    let fixture = Fixture::new();
    let harness = mock().await;
    let config = fixture.config(&harness.mock.url, 1);
    let script = fixture.script("quiet.json", &json!({}));
    let run_dir = fixture.root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[
            (FAKE_ENV, script.to_str().unwrap()),
            ("AIPERF_LOG", "error"),
        ],
    );
    assert!(result.success(), "stderr={}", result.stderr);
    let log = fs::read_to_string(run_dir.join("logs/aiperf.log")).unwrap();
    // INFO milestones are below the error threshold; the file-only line is not
    // filtered by target either, so only the bind itself is asserted.
    assert!(run_dir.join("logs").is_dir(), "{log}");
}

#[tokio::test]
async fn one_name_selector_executes_all_duplicate_members_including_an_exact_repeat() {
    let fixture = Fixture::with_members(
        ["network = \"no-network\"\n"; 3],
        [("shared", "alpha"), ("shared", "beta"), ("shared", "alpha")],
    );
    let harness = mock().await;
    let config = fixture.config(&harness.mock.url, 1);
    let mut document: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_yaml::from_slice(&fs::read(&config).unwrap()).unwrap();
    let aiperf_eval::capture::run_config::DatasetConfig::Harbor { tasks, .. } =
        &mut document.dataset
    else {
        panic!("Harbor fixture")
    };
    *tasks = vec!["shared".into()];
    document.run = None;
    document.endpoint_profiles.remove("b");
    fs::write(&config, serde_yaml::to_string(&document).unwrap()).unwrap();
    let script = fixture.script("duplicates.json", &json!({}));
    let run_dir = fixture.root.path().join("duplicates");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert!(
        result.success(),
        "stdout={} stderr={}",
        result.stdout,
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["schema_version"], "aiperf.eval.run-summary/1");
    assert_eq!(summary["scope"], "multi_trial");
    assert_eq!(summary["counts"]["repetitions"], 3);
    let rows = results(&run_dir);
    assert_eq!(rows.len(), 3);
    for ordinal in 0..3 {
        // Protected result rows carry execution IDs; authored names and original
        // ordinals are retained separately in the plan.
        let id = format!("shared.{ordinal:08}");
        let row = rows.iter().find(|row| row["task_id"] == id).unwrap();
        assert_eq!(row["reward"], if ordinal == 1 { 0.0 } else { 1.0 });
        assert!(
            run_dir
                .join(format!(
                    "trials/a/shared.{ordinal:08}/rep-0/trial-0/trial.json"
                ))
                .is_file()
        );
    }
    let report = aiperf_eval::runs::reporting::reader::read_run_dir(&run_dir).unwrap();
    assert_eq!(report.profiles["a"].tasks.len(), 3);
    for ordinal in 0..3 {
        let id = format!("shared.{ordinal:08}");
        assert!(
            report.profiles["a"]
                .tasks
                .iter()
                .any(|task| task.raw_id == id)
        );
        assert_eq!(report.plan.task_names[&id], "shared");
    }
}

/// The flags-only Harbor shortcut shares the same provider-free policy gate:
/// a split verifier cannot be changed to in_place, and this refusal must not
/// depend on a local Docker daemon being present.
#[tokio::test]
async fn shortcut_in_place_verifier_conflict_is_refused_before_image_work() {
    let fixture = Fixture::with_split_verifier();
    let harness = mock().await;
    let result = harness.run_no_server(&format!(
        "eval run --dataset-lock '{}' --repository '{}={}' -m hosted_vllm/fixture-model --url '{}/v1' --cache-dir '{}' --verify in_place --no-capture-raw",
        fixture.lock.display(),
        TASK_URL,
        fixture.tasks.display(),
        harness.mock.url,
        fixture.root.path().join("job").display(),
    ));
    assert!(!result.success(), "{}", result.stdout);
    assert!(
        result
            .stderr
            .contains("in_place conflicts with the task's separate verifier"),
        "{}",
        result.stderr
    );
    assert!(
        !result.stderr.to_ascii_lowercase().contains("docker"),
        "policy refusal must precede provider inspection: {}",
        result.stderr
    );
}

#[tokio::test]
async fn shortcut_sample_and_limit_keep_exact_partial_duplicate_members_through_yaml_and_run() {
    use aiperf_eval::capture::run_config::{DatasetConfig, EvalRunConfig};
    let fixture = Fixture::with_members(
        ["network = \"no-network\"\n"; 3],
        [("shared", "alpha"), ("shared", "beta"), ("shared", "alpha")],
    );
    let harness = mock().await;
    let lock = aiperf_eval::model::wire::import::HarborDatasetLockV1::from_json_bytes(
        &fs::read(&fixture.lock).unwrap(),
    )
    .unwrap();
    let script = fixture.script("partial-duplicates.json", &json!({}));
    for (label, selection_flags, expected) in [
        (
            "sample",
            "--sample 2",
            lock.select(&["shared".into()], Some(2))
                .unwrap()
                .ordinals()
                .to_vec(),
        ),
        ("limit", "--n-tasks 1", vec![0]),
    ] {
        let printed = harness.run_no_server(&format!(
            "eval run --dataset-lock '{}' --repository '{}={}' -m hosted_vllm/fixture-model --url '{}/v1' --cache-dir '{}' --no-capture-raw --print-config {selection_flags}",
            fixture.lock.display(), TASK_URL, fixture.tasks.display(), harness.mock.url, fixture.root.path().join("cache").display(),
        ));
        assert!(printed.success(), "{}", printed.stderr);
        let mut config: EvalRunConfig = serde_yaml::from_str(&printed.stdout).unwrap();
        let DatasetConfig::Harbor {
            lock: configured_lock,
            selected_ordinals,
            ..
        } = &mut config.dataset
        else {
            panic!("Harbor fixture")
        };
        assert_eq!(selected_ordinals.as_ref().unwrap(), &expected);
        // print-config names job-relative artifacts. This fixture supplies its
        // pinned lock and fake-runtime builds rather than preparing Docker images.
        *configured_lock = fixture.lock.clone();
        config.sandbox.as_mut().unwrap().image_ledger = None;
        let path = fixture.root.path().join(format!("partial-{label}.yaml"));
        fs::write(&path, serde_yaml::to_string(&config).unwrap()).unwrap();
        let run_dir = fixture.root.path().join(format!("partial-{label}"));
        let output = harness.run_no_server_env(
            &format!("eval run '{}' -o '{}'", path.display(), run_dir.display()),
            &[(FAKE_ENV, script.to_str().unwrap())],
        );
        assert!(
            output.success(),
            "stdout={} stderr={}",
            output.stdout,
            output.stderr
        );
        let plan: aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument =
            serde_json::from_slice(&fs::read(run_dir.join("plan.json")).unwrap()).unwrap();
        let mut actual: Vec<_> = plan.tasks.iter().map(|task| task.ordinal).collect();
        actual.sort_unstable();
        assert_eq!(actual, expected);
        let selection = lock
            .select_ordinals(&["shared".into()], &expected, None)
            .unwrap();
        assert_eq!(plan.selection_sha256, selection.digest_sha256());
        let rows = results(&run_dir);
        assert_eq!(rows.len(), expected.len());
        let expected_ids: std::collections::BTreeSet<_> = expected
            .iter()
            .map(|ordinal| {
                if expected.len() == 1 {
                    "shared".to_owned()
                } else {
                    format!("shared.{ordinal:08}")
                }
            })
            .collect();
        let actual_ids: std::collections::BTreeSet<_> = rows
            .iter()
            .map(|row| row["task_id"].as_str().unwrap().to_owned())
            .collect();
        assert_eq!(expected_ids, actual_ids);
        let report = aiperf_eval::runs::reporting::reader::read_run_dir(&run_dir).unwrap();
        assert_eq!(report.profiles["default"].tasks.len(), expected.len());
        for id in expected_ids {
            assert_eq!(report.plan.task_names[&id], "shared");
        }
    }
}

#[tokio::test]
async fn eval_run_suite_over_the_fake_runtime_journals_records_and_results() {
    let fixture = Fixture::new();
    let harness = mock().await;
    let config = fixture.config(&harness.mock.url, 2);
    // Verify-only retries need independently replayable frozen inputs, not
    // the authored shared mode's live environment and whole-agent retry.
    let document = fs::read_to_string(&config).unwrap();
    fs::write(
        &config,
        document.replace(
            "sandbox: { verifier_egress: none }",
            "sandbox: { verify: fresh, verifier_egress: none }",
        ),
    )
    .unwrap();
    let script = fixture.script(
        "faults.json",
        &json!({ "faults": [{ "task": "gamma", "op": "verifier", "times": 1 }] }),
    );
    let run_dir = fixture.root.path().join("run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert!(
        result.success(),
        "exit={} stdout={} stderr={}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["schema_version"], "aiperf.eval.run-summary/1");
    assert_eq!(summary["scope"], "multi_trial");
    assert_eq!(summary["complete"], true);
    assert_eq!(summary["counts"]["repetitions"], 6);
    assert_eq!(summary["counts"]["passed"], 4);
    assert_final_artifacts(&run_dir);
    // The run log persists the lifecycle milestones, including the file-only
    // completion line that never reaches the console.
    let log = fs::read_to_string(run_dir.join("logs/aiperf.log")).unwrap();
    for milestone in [
        "eval run starting",
        "trial starting",
        "agent finished",
        "verification finished",
        "trial finished",
        "eval run finished",
    ] {
        assert!(log.contains(milestone), "missing {milestone:?} in:\n{log}");
    }
    // The suite-start line must carry the requested repetition population, the
    // trial pool size and the pool's binding rule as three *distinct* fields.
    // The vocabulary rename rewrote the pool field onto the requested-count
    // key, so the line reported that key twice and named no pool at all; this
    // pins the separation. The fixture authors `concurrency.trials: 2` over
    // three tasks at two repetitions, so the requested count and the pool size
    // differ and a collision shows.
    let suite_start = log
        .lines()
        .find(|line| line.contains("eval suite starting"))
        .unwrap_or_else(|| panic!("missing the suite-start line in:\n{log}"));
    assert!(suite_start.contains("repetitions=6"), "{suite_start}");
    assert!(suite_start.contains("trial_pool=2"), "{suite_start}");
    assert!(suite_start.contains("trials_bound_by="), "{suite_start}");
    assert!(
        !result.stderr.contains("eval run finished"),
        "the completion line is file-only"
    );
    // Completion publishes report + metrics without a second CLI command;
    // stdout remains the single suite JSON, and the human display is stderr.
    assert!(result.stderr.contains("Scored-repetition mean"));
    assert!(
        result
            .stderr
            .contains("scored-repetition mean n=3 repetitions")
    );
    // A piped console's stderr carries exactly the artifact's bytes.
    let console_txt = fs::read_to_string(run_dir.join("eval_export_console.txt")).unwrap();
    assert!(
        result.stderr.contains(&console_txt),
        "piped stderr must equal the console artifact bytes:\nstderr:\n{}\nartifact:\n{console_txt}",
        result.stderr
    );
    assert!(
        result
            .stderr
            .contains("3 trials with records · 0 trials missing")
    );
    assert!(result.stderr.contains("crash billing is incomplete"));
    for artifact in ["report.json", "report.md"] {
        let bytes = fs::read_to_string(run_dir.join(artifact)).unwrap();
        assert!(!bytes.contains(&harness.mock.url), "{artifact}");
        assert!(!bytes.contains("fixture-model"), "{artifact}");
        assert!(bytes.contains("trajectory usage counters are known-only/incomplete"));
    }
    for profile in PROFILES {
        let metrics: Value = serde_json::from_slice(
            &fs::read(run_dir.join(format!("metrics/{profile}.json"))).unwrap(),
        )
        .unwrap();
        let records = expected_records(&run_dir, profile);
        assert_eq!(
            metrics["eval"]["calls"].as_u64().unwrap(),
            records.len() as u64
        );
        assert_eq!(metrics["eval"]["trials_with_records"], 3);
        assert_eq!(metrics["eval"]["trials_missing_records"], 0);
        assert!(metrics["time_to_first_token"]["p50"].as_f64().is_some());
        assert!(metrics.get("is_complete").is_none());
        assert!(metrics.get("was_cancelled").is_none());
    }

    let events = journal(&run_dir);
    let retries = of_kind(&events, "trial_retry");
    assert_eq!(retries.len(), 1, "{events:#?}");
    assert_eq!(retries[0]["verify_only"], true);
    assert_eq!(retries[0]["key"]["repetition"]["task_id"], "gamma");
    let retried = &retries[0]["key"];
    let starts: Vec<&Value> = of_kind(&events, "trial_started")
        .into_iter()
        .filter(|start| &start["key"] == retried)
        .collect();
    assert_eq!(starts.len(), 2, "the same attempt key, twice");
    assert_eq!(starts[0]["verify_only"], false);
    assert_eq!(starts[1]["verify_only"], true);
    let attempt = run_dir.join(key_directory(retried));
    for path in [
        "verify-0/verification.json",
        "verify-1/verification.json",
        "patch.diff",
        "records.jsonl",
    ] {
        assert!(attempt.join(path).is_file(), "{path}");
    }
    // The agent ran once: the verify-only rerun wrote no second records file
    // and the profile's records hold the trial once.
    assert_eq!(
        of_kind(&events, "trial_finished")
            .iter()
            .filter(|finished| &finished["key"] == retried)
            .count(),
        2
    );
    // The written suite plan round-trips through the strict reporting
    // reader (EvalRunPlanWire): `eval report` regenerates from the run
    // directory and a self-compare reaches a verdict (exit 0/3/4 — the
    // fixture's single repository cluster makes the verdict `inconclusive`
    // by construction; a reader rejection would be a usage/error exit).
    let report = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
    assert!(report.success(), "eval report failed: {}", report.stderr);
    let compare = harness.run_no_server(&format!(
        "eval compare '{}' '{}' --endpoint-profile-a a --endpoint-profile-b a",
        run_dir.display(),
        run_dir.display()
    ));
    assert!(
        [0, 3, 4].contains(&compare.exit_code) && compare.stdout.contains("verdict:"),
        "eval compare must reach a verdict, not a reader failure: exit={} stdout={} stderr={}",
        compare.exit_code,
        compare.stdout,
        compare.stderr
    );
}

#[tokio::test]
async fn eval_regrade_retains_grades_when_required_report_refuses_eligibility() {
    let fixture = Fixture::new();
    let harness = mock().await;
    let config = fixture.config(&harness.mock.url, 1);
    // The regrade re-verifies against the recorded offline image posture, so
    // the fake daemon's images must persist across processes.
    let script = fixture.script(
        "faults.json",
        &json!({"faults": [], "image_store": fixture.root.path().join("fake-image-store.json")}),
    );
    let run_dir = fixture.root.path().join("run");
    let initial = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert!(initial.success(), "{}", initial.stderr);
    assert!(run_dir.join("report.json").is_file());
    assert!(run_dir.join("report.md").is_file());
    let key = aiperf_eval::runs::trial::eligibility::EligibilityKey {
        lock_sha256: "ff".repeat(32),
        image_ledger_sha256: None,
        verify: aiperf_eval::model::wire::policy::VerifyMode::Fresh,
        verifier_egress: aiperf_eval::model::wire::policy::VerifierEgress::Authored,
        verifier_version: aiperf_eval::runs::trial::eligibility::VERIFIER_VERSION.to_owned(),
        oracle_budget: aiperf_eval::runs::trial::eligibility::OracleBudgetPolicy::TaskAuthored,
        task_timing: None,
        program_timing: None,
    };
    fs::write(
        run_dir.join("eligibility.json"),
        serde_json::to_vec(&json!({
            "schema": "aiperf.eval.eligibility/3", "key_sha256": key.digest().unwrap(),
            "key": key, "complete": true, "tasks": [], "pending": [], "uv_unproven": [],
            "known_issues": {
                "version": 1, "sha256": "cc".repeat(32),
                "dataset": "swebench-verified", "applies": false
            },
            "counts": {
                "eligible": 0, "excluded": 0, "excluded_known": [],
                "excluded_unexplained": [], "eligible_known_issues": [],
                "infrastructure_failed": 0
            },
        }))
        .unwrap(),
    )
    .unwrap();
    let regraded = harness.run_no_server_env(
        &format!("eval regrade '{}'", run_dir.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert_eq!(regraded.exit_code, 3, "{}", regraded.stderr);
    let document: Value = serde_json::from_str(regraded.stdout.trim()).unwrap();
    assert_eq!(document["schema_version"], "aiperf.eval.run-summary/1");
    assert_eq!(document["scope"], "multi_trial");
    assert_eq!(document["generation"], 1);
    assert_eq!(document["complete"], false);
    assert_eq!(document["reports_complete"], false);
    assert_eq!(document["counts"]["scored"], 6);
    assert_eq!(document["counts"]["repetitions"], 6);
    assert!(
        regraded
            .stderr
            .contains("required eval run reports incomplete")
    );
    let retained_results = fs::read(run_dir.join("results.jsonl")).unwrap();
    let rows = results(&run_dir);
    assert_eq!(rows.len(), 6);
    for row in rows {
        assert_eq!(row["classification"]["kind"], "scored");
        assert_eq!(row["classification"]["authority"], "aiperf_verified");
        assert!(row["reward"].is_number());
    }
    assert!(
        regraded.stderr.contains("eligibility key mismatch"),
        "{}",
        regraded.stderr
    );
    assert!(!run_dir.join("report.json").exists());
    assert!(!run_dir.join("report.md").exists());
    let events: Vec<Value> = fs::read_to_string(run_dir.join("journal.1.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.last().unwrap()["event"]["kind"], "closed");
    let explicit = harness.run_no_server(&format!("eval report '{}'", run_dir.display()));
    assert_eq!(explicit.exit_code, 1);
    assert!(
        explicit.stderr.contains("eligibility key mismatch"),
        "{}",
        explicit.stderr
    );
    assert_eq!(
        fs::read(run_dir.join("results.jsonl")).unwrap(),
        retained_results
    );
    // The same decided 3 survives an undelivered stdout summary. The
    // multi-trial report's exit code is decided from the final outcome, so a
    // genuine stdout write failure (ENOSPC, not the quiet EPIPE) must keep 3
    // rather than become the runtime-failure 1.
    let (code, stderr) = harness.run_no_server_env_with_full_stdout(
        &format!("eval regrade '{}'", run_dir.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert_eq!(
        code,
        Some(3),
        "a decided infrastructure exit must survive a failed stdout summary write, stderr:\n{stderr}"
    );
}

/// One selected member and profile still take the suite scheduler route.
/// The fake has no task-image ledger and is never presented as ledger-backed
/// isolation or a Docker measurement.
fn full_config(fixture: &Fixture, mock_url: &str) -> PathBuf {
    let config = fixture.root.path().join("full-capture.yaml");
    write(
        &config,
        &format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{}"
  repositories: {{ "{TASK_URL}": "{}" }}
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [alpha]
endpoint_profiles:
  a: {{ urls: ["{mock_url}/v1"], model: "fixture-model", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 4, wall_time_seconds: 120 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 8 }}
sandbox: {{ verify: fresh, verifier_egress: none }}
run:
  seed: 7
  retry: {{ max_trials: 1 }}
  concurrency: {{ trials: 1 }}
"#,
            fixture.lock.display(),
            fixture.tasks.display()
        ),
    );
    config
}

/// E1 survives the suite route, report, idempotent resume and verify-only regrade.
/// The source manifest is unchanged after locking; advisory values mirror SWE tasks.
#[tokio::test]
async fn suite_environment_disclosure_survives_resume_regrade_and_report() {
    let fixture = Fixture::with_environment(
        "network = \"public\"\nstorage = \"10G\"\nbuild_timeout_sec = 1800.0\nstartup_timeout_sec = 120.0\n",
    );
    let harness = mock().await;
    for (third_environment, expected_counts) in [
        ("network = \"public\"\n", vec![2]),
        ("network = \"public\"\nstorage = \"20G\"\n", vec![1, 2]),
    ] {
        let grouped = Fixture::with_environments([
            "network = \"public\"\nstorage = \"10G\"\n",
            "network = \"public\"\nstorage = \"10G\"\n",
            third_environment,
        ]);
        let config = full_config(&grouped, &harness.mock.url);
        let bytes = fs::read_to_string(&config)
            .unwrap()
            .replace("tasks: [alpha]", "tasks: [alpha, beta, gamma]");
        fs::write(&config, bytes).unwrap();
        // Resume/regrade bind the recorded offline image posture: persist the
        // fake daemon's images so the later processes find them local.
        let script = grouped.script(
            "grouped-e1.json",
            &json!({"image_store": grouped.root.path().join("fake-image-store.json")}),
        );
        let run = grouped.root.path().join("grouped-e1-run");
        for command in [
            format!("eval run '{}' -o '{}'", config.display(), run.display()),
            format!("eval resume '{}'", run.display()),
            format!("eval regrade '{}'", run.display()),
        ] {
            let result =
                harness.run_no_server_env(&command, &[(FAKE_ENV, script.to_str().unwrap())]);
            assert!(result.success(), "{command}: {}", result.stderr);
            let started = command.split(' ').take(2).collect::<Vec<_>>().join(" ");
            let log = fs::read_to_string(run.join("logs/aiperf.log")).unwrap();
            assert!(
                log.contains(&format!("{started} starting")),
                "{command}: {log}"
            );
            let warnings: Vec<_> = result
                .stderr
                .lines()
                .filter(|line| {
                    line.contains("task requests are recorded but not enforced by this run")
                })
                .collect();
            assert_eq!(warnings.len(), expected_counts.len(), "{}", result.stderr);
            for count in &expected_counts {
                assert!(
                    warnings
                        .iter()
                        .any(|line| line.contains(&format!("task_count={count}"))),
                    "{}",
                    result.stderr
                );
            }
            for warning in warnings {
                for task in ["alpha", "beta", "gamma"] {
                    assert!(!warning.contains(task), "private id in warning: {warning}");
                }
            }
        }
    }
    let config = full_config(&fixture, &harness.mock.url);
    // The resume/regrade rebind the recorded offline image posture, so the
    // fake daemon's images must persist across processes.
    let script = fixture.script(
        "e1-healthy.json",
        &json!({"image_store": fixture.root.path().join("fake-image-store.json")}),
    );
    let run = fixture.root.path().join("e1-run");
    let expected = json!({
        "network": "public", "verifier_network": "no-network",
        "unenforced_requests": {"storage_mb": 10240, "build_timeout_secs": 1800.0, "startup_timeout_secs": 120.0}
    });
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert!(result.success(), "{}", result.stderr);
    assert!(
        result
            .stderr
            .contains("task requests are recorded but not enforced by this run"),
        "{}",
        result.stderr
    );
    let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
    assert_eq!(summary["environment"]["alpha"], expected);
    let plan_bytes = fs::read(run.join("plan.json")).unwrap();
    let plan: Value = serde_json::from_slice(&plan_bytes).unwrap();
    assert_eq!(plan["environment"]["alpha"], expected);
    assert_eq!(results(&run)[0]["environment"], expected);
    let initial_results = fs::read(run.join("results.jsonl")).unwrap();
    for command in ["resume", "regrade"] {
        let result = harness.run_no_server_env(
            &format!("eval {command} '{}'", run.display()),
            &[(FAKE_ENV, script.to_str().unwrap())],
        );
        assert!(result.success(), "{command}: {}", result.stderr);
        assert!(
            result
                .stderr
                .contains("task requests are recorded but not enforced by this run")
        );
        let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
        assert_eq!(summary["environment"], plan["environment"]);
        assert_eq!(fs::read(run.join("plan.json")).unwrap(), plan_bytes);
        assert_eq!(
            fs::read(run.join("results.jsonl")).unwrap(),
            initial_results
        );
        let report = harness.run_no_server(&format!("eval report '{}'", run.display()));
        assert!(report.success(), "{}", report.stderr);
        let report: Value =
            serde_json::from_slice(&fs::read(run.join("report.json")).unwrap()).unwrap();
        let caveats = report["caveats"].to_string();
        assert!(caveats.contains("storage_mb=10240"));
        assert!(caveats.contains("build_timeout_secs=1800"));
        assert!(caveats.contains("startup_timeout_secs=120"));
        assert!(caveats.contains("agent network public; verifier network no-network"));
        assert!(caveats.contains("recorded, not enforced"));
        assert!(
            !caveats.contains("alpha"),
            "private task id in caveat: {caveats}"
        );
        let markdown = fs::read_to_string(run.join("report.md")).unwrap();
        assert!(markdown.contains("recorded, not enforced"));
    }
    // Disclosure is plan-bound: dropping a row label must not silently suppress a
    // caveat. `results.jsonl` is a derived artifact, so the immutable publication
    // rebuilds every row from the authoritative plan and journal instead of
    // trusting the edited file: the report succeeds and the plan's disclosure is
    // restored, so the caveat survives the edit.
    let mut row = results(&run).remove(0);
    row.as_object_mut().unwrap().remove("environment");
    fs::write(run.join("results.jsonl"), format!("{row}\n")).unwrap();
    let report = harness.run_no_server(&format!("eval report '{}'", run.display()));
    assert!(report.success(), "{}", report.stderr);
    assert_eq!(
        results(&run)[0]["environment"],
        expected,
        "the rebuilt row must carry the plan's disclosure"
    );
    fs::write(run.join("results.jsonl"), &initial_results).unwrap();
    const CANARY: &str = "PRIVATE_HS9_DISCLOSURE_CANARY";
    for field in ["network", "verifier_network", "unenforced_requests"] {
        for artifact in ["plan", "result"] {
            let mut malformed = if artifact == "plan" {
                plan.clone()
            } else {
                results(&run).remove(0)
            };
            let environment = if artifact == "plan" {
                &mut malformed["environment"]["alpha"]
            } else {
                &mut malformed["environment"]
            };
            environment[field] = if field == "unenforced_requests" {
                json!({(CANARY): 1})
            } else {
                json!(CANARY)
            };
            let path = if artifact == "plan" {
                run.join("plan.json")
            } else {
                run.join("results.jsonl")
            };
            fs::write(&path, format!("{malformed}\n")).unwrap();
            assert!(fs::read_to_string(&path).unwrap().contains(CANARY));
            if artifact == "result" {
                // A derived row is rebuilt from the authoritative plan and
                // journal, so an injected label is dropped rather than refused,
                // and it never reaches a caveat, the report or any diagnostic.
                let reported = harness.run_no_server(&format!("eval report '{}'", run.display()));
                assert!(reported.success(), "{}", reported.stderr);
                assert!(
                    !fs::read_to_string(run.join("results.jsonl"))
                        .unwrap()
                        .contains(CANARY),
                    "the rebuilt row kept the injected label"
                );
                assert!(
                    !reported.stderr.contains(CANARY),
                    "protected value echoed: {}",
                    reported.stderr
                );
                assert!(
                    !reported.stdout.contains(CANARY),
                    "protected value echoed: {}",
                    reported.stdout
                );
                // `eval compare` and the Harbor export read the row itself
                // rather than the rebuilt publication, so the malformed row is
                // re-injected before they run: the rebuild explains the report
                // expectation, not theirs, and their refusal and redaction
                // coverage must stay.
                fs::write(run.join("results.jsonl"), format!("{malformed}\n")).unwrap();
            }
            let mut commands = vec![
                format!(
                    "eval compare '{}' '{}' --endpoint-profile-a a --endpoint-profile-b a",
                    run.display(),
                    run.display()
                ),
                format!("eval export '{}' --format harbor", run.display()),
            ];
            if artifact == "plan" {
                commands.insert(0, format!("eval report '{}'", run.display()));
                commands.push(format!("eval resume '{}'", run.display()));
                commands.push(format!("eval regrade '{}'", run.display()));
            }
            for command in commands {
                let result = harness.run_no_server(&command);
                assert_eq!(
                    result.exit_code, 1,
                    "malformed {artifact}.{field} did not reach decode refusal: {command}; {}",
                    result.stderr
                );
                let category = if artifact == "result" {
                    "invalid result row"
                } else if command.starts_with("eval resume ")
                    || command.starts_with("eval regrade ")
                {
                    "plan.json is not a valid eval run plan"
                } else {
                    "invalid eval run plan"
                };
                assert!(result.stderr.contains(category), "{}", result.stderr);
                assert!(
                    !result.stderr.contains(CANARY),
                    "protected value echoed: {}",
                    result.stderr
                );
                assert!(
                    !result.stdout.contains(CANARY),
                    "protected value echoed: {}",
                    result.stdout
                );
            }
            fs::write(run.join("plan.json"), &plan_bytes).unwrap();
            fs::write(run.join("results.jsonl"), &initial_results).unwrap();
        }
    }
}

/// The actual one-member suite writes a graded result and a complete capture,
/// then that SAME run is inspected, exported and replayed as recorded requests.
/// Real native request-plane and trial output over a fake container provider;
/// no real-Docker local/Git execution or filesystem-fallback proof is claimed.
#[tokio::test]
async fn eval_run_local_git_raw_capture_is_refused_or_absent() {
    for is_git in [false, true] {
        for raw in [None, Some(false), Some(true)] {
            let fixture = Fixture::new();
            let harness = mock().await;
            let config = full_config(&fixture, &harness.mock.url);
            let dataset = if is_git {
                json!({ "kind": "git", "repository": fixture.tasks,
                    "revision": git(&fixture.tasks, &["rev-parse", "HEAD"]), "path": "tasks/alpha" })
            } else {
                json!({ "kind": "local", "path": fixture.tasks.join("tasks/alpha") })
            };
            let scaffold = fs::read_to_string(&config).unwrap();
            let body = scaffold.split_once("endpoint_profiles:").unwrap().1;
            let body = body.split("\nrun:\n").next().unwrap();
            let capture = raw.map_or(String::new(), |raw| format!("capture: {{ raw: {raw} }}\n"));
            let body = body.replace("sandbox:", &format!("{capture}sandbox:"));
            write(
                &config,
                &format!("schema: aiperf.eval/1\ndataset: {dataset}\nendpoint_profiles:{body}"),
            );
            let script = fixture.script("raw-off.json", &json!({}));
            let run = fixture.root.path().join("raw-off-run");
            let result = harness.run_no_server_env(
                &format!("eval run '{}' -o '{}'", config.display(), run.display()),
                &[(FAKE_ENV, script.to_str().unwrap())],
            );
            if raw == Some(true) {
                assert!(!result.success());
                assert!(
                    result
                        .stderr
                        .contains("not yet supported for dataset.kind: local or git"),
                    "{}",
                    result.stderr
                );
                assert!(!run.exists(), "refusal must precede provisioning/output");
                continue;
            }
            assert!(
                result.success(),
                "git={is_git}, raw={raw:?}: {}",
                result.stderr
            );
            let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
            assert_eq!(summary["reward"], 1.0);
            let attempt = run.join("trials/a/aiperf_s6a-alpha/rep-0/trial-0");
            let document: Value =
                serde_json::from_slice(&fs::read(attempt.join("trial.json")).unwrap()).unwrap();
            assert!(document.get("client_capture").is_none());
            assert!(!attempt.join("raw.jsonl").exists());
            assert!(!fs::read(attempt.join("records.jsonl")).unwrap().is_empty());
            let plan: Value =
                serde_json::from_slice(&fs::read(run.join("plan.json")).unwrap()).unwrap();
            if raw.is_none() {
                assert!(plan.get("capture").is_none());
            } else {
                assert_eq!(plan["capture"]["raw"], false);
            }
        }
    }
}

/// Both Harbor compositions persist real client exchanges. The container
/// provider is fake; request-plane, grading lifecycle and raw publication are real.
#[tokio::test]
async fn eval_run_harbor_raw_capture_single_and_suite() {
    use super::test_eval_run_echo::assert_client_raw_capture;
    for is_suite in [false, true] {
        let fixture = Fixture::new();
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 2,
            no_tokenizer: true,
            chat_bash_script: true,
            chat_bash_script_commands: vec![COMMAND.to_owned()],
            request_capture_capacity: 8,
            chat_response_headers: vec![
                "set-cookie: session=n1-secret".to_owned(),
                "x-test-marker: n1-control".to_owned(),
            ],
            ..Default::default()
        })
        .await;
        let config = full_config(&fixture, &harness.mock.url);
        let authored = fs::read_to_string(&config)
            .unwrap()
            .replace("sandbox:", "capture: { raw: true }\nsandbox:")
            .replace(
                "streaming: true }",
                "streaming: true, api_key_env: AIPERF_E2E_RAW_KEY }",
            );
        let authored = if is_suite {
            authored.as_str()
        } else {
            authored.split("\nrun:\n").next().unwrap()
        };
        fs::write(&config, authored).unwrap();
        // The suite arm's regrade re-verifies under the recorded offline
        // image posture: persist the fake daemon's images across processes.
        let script = fixture.script(
            "raw-healthy.json",
            &json!({"image_store": fixture.root.path().join("fake-image-store.json")}),
        );
        let run = fixture.root.path().join("raw-run");
        let env = [
            (FAKE_ENV, script.to_str().unwrap()),
            ("AIPERF_E2E_RAW_KEY", "sk-n1-fixture"),
        ];
        let result = harness.run_no_server_env(
            &format!("eval run '{}' -o '{}'", config.display(), run.display()),
            &env,
        );
        assert!(
            result.success(),
            "single/suite={is_suite}: {}",
            result.stderr
        );
        let summary: Value = serde_json::from_str(result.stdout.trim()).unwrap();
        if is_suite {
            assert_eq!(summary["counts"]["passed"], 1);
            assert_eq!(results(&run)[0]["classification"]["kind"], "scored");
        } else {
            assert_eq!(summary["reward"], 1.0);
        }
        let attempt = run.join("trials/a/alpha/rep-0/trial-0");
        // The shell preset's double-confirm adds the confirming submit
        // exchange: bash, the first submit, and its re-emit.
        assert_client_raw_capture(&attempt, &harness.mock.state.request_captures(), 3);
        if is_suite {
            let raw_before = fs::read(attempt.join("raw.jsonl")).unwrap();
            let document_before = fs::read(attempt.join("trial.json")).unwrap();
            let regrade =
                harness.run_no_server_env(&format!("eval regrade '{}'", run.display()), &env);
            assert!(regrade.success(), "regrade: {}", regrade.stderr);
            assert_eq!(fs::read(attempt.join("raw.jsonl")).unwrap(), raw_before);
            assert_eq!(
                fs::read(attempt.join("trial.json")).unwrap(),
                document_before
            );
            assert_eq!(
                harness
                    .mock
                    .state
                    .request_captures()
                    .iter()
                    .filter(|capture| capture.route == "/v1/chat/completions")
                    .count(),
                3
            );
            assert_eq!(results(&run)[0]["classification"]["kind"], "scored");
        }
    }
}

/// HTTPS pointed at a plain HTTP mock must remain an infrastructure failure,
/// never a score: the native request plane's own pre-exchange connect/TLS
/// failure classifies the trial, with no capture plane involved.
#[tokio::test]
async fn eval_run_suite_https_transport_failure_is_never_scored() {
    let fixture = Fixture::new();
    let harness = mock().await;
    // The TLS authority grammar requires a DNS name, not an IP literal.
    // localhost resolves only locally; either connect/handshake failure stays
    // infrastructure. This test deliberately makes no certificate-root claim.
    let https_url = format!("https://localhost:{}", harness.mock.port);
    let config = full_config(&fixture, &https_url);
    let script = fixture.script("tls-failure-healthy.json", &json!({}));
    let run = fixture.root.path().join("tls-failure-run");
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    // Incomplete suites can return nonzero; the raw result is the authority.
    assert!(run.join("results.jsonl").is_file(), "{}", result.stderr);
    let results = results(&run);
    assert_eq!(results.len(), 1);
    // A provider that could not be reached is excluded as an invalid
    // measurement, not reported as an infrastructure failure: `retry_after`
    // matches exactly this pair (`Excluded { InvalidMeasurement }` with a
    // `ProviderFailed` stop) to schedule a provider retry, so the excluded kind
    // is the contract, not a demotion. What must never happen -- and is what
    // this test exists for -- is the trial being scored.
    assert_eq!(
        results[0]["classification"]["kind"], "excluded",
        "{results:?}"
    );
    assert_eq!(
        results[0]["classification"]["reason"], "invalid_measurement",
        "{results:?}"
    );
    assert_eq!(
        results[0]["stop"]["provider_failed"]["class"], "unavailable",
        "{results:?}"
    );
    assert!(results[0]["reward"].is_null());
}

/// `eval run` killed (SIGKILL) while `beta` is mid-agent, then `eval resume`:
/// the interrupted journal is a byte prefix of the final one, the in-flight
/// trials rerun as new trials, and the final artifacts are exact.
#[tokio::test]
async fn eval_resume_after_sigkill_completes_the_suite() {
    // The scheduler reserves one core per trial from the host's logical cores,
    // and this scenario holds two trials blocked while a third runs everything
    // else, so a host with fewer than three cores can never admit the unblocked
    // trials (a 2 vCPU CI runner admits only the two blocked ones).
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    if cores < 3 {
        eprintln!(
            "skipping eval_resume_after_sigkill_completes_the_suite: needs 3 host cores \
             to admit two blocked trials plus one runner, found {cores}"
        );
        return;
    }
    let fixture = Fixture::new();
    let harness = mock().await;
    // Three workers: the two blocked `beta` trials hold two, the third runs
    // everything else.
    let config = fixture.config(&harness.mock.url, 3);
    // The resume rebinds the recorded offline image posture, so the fake
    // daemon's images persist in a store shared by both scripts' processes.
    let image_store = fixture.root.path().join("fake-image-store.json");
    let blocking = fixture.script(
        "block.json",
        &json!({ "blocked_tasks": ["beta"], "image_store": image_store }),
    );
    let run_dir = fixture.root.path().join("run");
    let run_stderr = fixture.root.path().join("run-stderr.txt");
    let mut child = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "run"])
    .arg(&config)
    .arg("-o")
    .arg(&run_dir)
    .env(FAKE_ENV, &blocking)
    .stdout(Stdio::null())
    // A file, not a pipe: nothing reads this stream while the run is live, so a
    // pipe would block the child once its console output filled the buffer.
    .stderr(fs::File::create(&run_stderr).unwrap())
    .spawn()
    .unwrap();
    let deadline = Instant::now() + crate::common::scaled_deadline(Duration::from_secs(120));
    loop {
        // A missing journal reads as empty: nothing has finished yet.
        let finished = fs::read_to_string(run_dir.join("journal.jsonl"))
            .unwrap_or_default()
            .lines()
            .filter(|line| line.contains("\"trial_finished\""))
            .count();
        if finished == 4 {
            break;
        }
        if let Some(status) = child.try_wait().unwrap() {
            panic!(
                "eval run exited early: {status}\nstderr:\n{}",
                fs::read_to_string(&run_stderr).unwrap_or_default()
            );
        }
        if Instant::now() >= deadline {
            let journal_tail = fs::read_to_string(run_dir.join("journal.jsonl"))
                .unwrap_or_default()
                .lines()
                .map(|line| line.chars().take(240).collect::<String>())
                .collect::<Vec<_>>()
                .join("\n");
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "the unblocked trials never finished ({finished} of 4 trials journaled \
                 finished)\njournal:\n{journal_tail}\nstderr:\n{}\nrun log:\n{}",
                fs::read_to_string(&run_stderr).unwrap_or_default(),
                fs::read_to_string(run_dir.join("logs/aiperf.log")).unwrap_or_default()
            );
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    child.kill().unwrap();
    child.wait().unwrap();
    let interrupted = fs::read(run_dir.join("journal.jsonl")).unwrap();
    let interrupted_events = journal(&run_dir);
    assert_eq!(of_kind(&interrupted_events, "trial_finished").len(), 4);
    let in_flight: Vec<Value> = of_kind(&interrupted_events, "trial_started")
        .into_iter()
        .filter(|start| start["key"]["repetition"]["task_id"] == "beta")
        .map(|start| start["key"].clone())
        .collect();
    assert_eq!(in_flight.len(), 2, "both beta trials were in flight");
    assert!(of_kind(&interrupted_events, "closed").is_empty());

    let healthy = fixture.script("healthy.json", &json!({ "image_store": image_store }));
    let result = harness.run_no_server_env(
        &format!("eval resume '{}'", run_dir.display()),
        &[(FAKE_ENV, healthy.to_str().unwrap())],
    );
    assert!(
        result.success(),
        "exit={} stdout={} stderr={}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    let final_journal = fs::read(run_dir.join("journal.jsonl")).unwrap();
    assert!(
        final_journal.starts_with(&interrupted),
        "resume appends; it never rewrites the interrupted journal"
    );
    assert_final_artifacts(&run_dir);
    // The interrupted trials were never journaled finished; each beta
    // trial finished as its next attempt.
    let events = journal(&run_dir);
    for key in &in_flight {
        assert!(
            !of_kind(&events, "trial_finished")
                .iter()
                .any(|finished| &finished["key"] == key),
            "an interrupted attempt is never journaled finished: {key}"
        );
        let mut next = key.clone();
        next["trial_index"] = json!(1);
        assert!(
            of_kind(&events, "trial_finished")
                .iter()
                .any(|finished| finished["key"] == next),
            "{next}"
        );
    }
    // Resuming the closed run is idempotent.
    let again = harness.run_no_server_env(
        &format!("eval resume '{}'", run_dir.display()),
        &[(FAKE_ENV, healthy.to_str().unwrap())],
    );
    assert!(again.success(), "{}", again.stderr);
    assert_eq!(
        fs::read(run_dir.join("journal.jsonl")).unwrap(),
        final_journal
    );
}

/// The source-input size policy in the one-command Harbor spec removes fixed
/// member caps. A missing lock must fail acquisition, not reject the name count.
#[tokio::test]
async fn a_suite_above_the_former_task_bound_reaches_lock_acquisition() {
    let root = tempfile::tempdir().unwrap();
    let names: Vec<String> = (0..10_001).map(|index| format!("t{index}")).collect();
    let config = root.path().join("eval.yaml");
    let lock = root.path().join("missing.lock.json");
    write(
        &config,
        &format!(
            r#"schema: aiperf.eval/1
dataset:
  kind: harbor
  lock: "{lock}"
  max_source_bytes: 1048576
  max_source_entries: 100
  tasks: [{}]
endpoint_profiles:
  a: {{ urls: ["http://127.0.0.1:9/v1"], model: "m", streaming: true }}
agent:
  kind: native
  preset: aiperf-shell-v1
  limits: {{ model_calls: 8 }}
  sampling: {{ temperature: 0.0, max_output_tokens: 64 }}
sandbox: {{ verifier_egress: none }}
"#,
            names.join(", "),
            lock = lock.display(),
        ),
    );
    let run_dir = root.path().join("run");
    let harness = AIPerfHarness::new_with(MockServerConfig::default()).await;
    let result = harness.run_no_server_env(
        &format!("eval run '{}' -o '{}'", config.display(), run_dir.display()),
        &[(FAKE_ENV, "/nonexistent/fake-script.json")],
    );
    assert!(!result.success());
    assert!(result.stdout.is_empty(), "{}", result.stdout);
    assert!(
        result
            .stderr
            .contains(&format!("unable to open {}", lock.display())),
        "the selection must reach lock acquisition: {}",
        result.stderr
    );
    assert!(!run_dir.exists(), "nothing was created");
}
