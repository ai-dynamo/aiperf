// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local/Git command-only journeys, raw reward goldens and the verbatim first run.

// The Docker journeys share Linux-only Harbor fixture helpers; the admission
// refusal below remains portable and never opens a source or Docker provider.
#[cfg(target_os = "linux")]
use super::test_eval_run_harbor::{DOCKER_E2E_LOCK, copy_tree};
use crate::common::exec_binary;
#[cfg(target_os = "linux")]
use crate::git_fixture::git;
#[cfg(target_os = "linux")]
use serde_json::Value;
use serde_json::json;
use std::fs;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
use std::process::Command;

#[cfg(target_os = "linux")]
fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/local_task")
}

/// Keeps an operator-owned image reference alive independently of eval's build tags.
#[cfg(target_os = "linux")]
struct RetainedImageTag(Option<String>);

#[cfg(target_os = "linux")]
impl RetainedImageTag {
    fn new(image_id: &str) -> Self {
        let retained = Self(Some(format!(
            "aiperf-s5e-override:{}",
            uuid::Uuid::new_v4()
        )));
        let output = Command::new("docker")
            .args(["image", "tag", image_id, retained.0.as_deref().unwrap()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "retain override image: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        retained
    }

    fn remove(mut self) {
        let output = Command::new("docker")
            .args(["image", "rm", "--no-prune", self.0.as_deref().unwrap()])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "remove retained override tag: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        self.0 = None;
    }
}

#[cfg(target_os = "linux")]
impl Drop for RetainedImageTag {
    fn drop(&mut self) {
        if let Some(tag) = &self.0 {
            // Best-effort compensation if a journey assertion panics; normal
            // completion checks the exact-tag removal in `remove`.
            let _ = Command::new("docker")
                .args(["image", "rm", "--no-prune", tag])
                .output();
        }
    }
}

#[cfg(target_os = "linux")]
fn run_document(
    root: &Path,
    dataset: Value,
    command: Option<Value>,
    verify: &str,
    image: Option<&str>,
) -> (Value, Value, Value) {
    let mut agent = json!({ "kind": "external" });
    if let Some(command) = command {
        agent["command"] = command;
    }
    let config = root.join(format!(
        "{verify}-{}-{}.yaml",
        agent.get("command").is_some(),
        image.is_some()
    ));
    let mut sandbox = json!({ "verify": verify });
    if let Some(image) = image {
        sandbox["image"] = Value::from(image);
    }
    fs::write(
        &config,
        serde_yaml::to_string(&json!({
            "schema": "aiperf.eval/1", "dataset": dataset, "agent": agent,
            "sandbox": sandbox,
        }))
        .unwrap(),
    )
    .unwrap();
    let output_dir = config.with_extension("run");
    let output = Command::new(exec_binary())
        .args(["eval", "run"])
        .arg(&config)
        .arg("-o")
        .arg(&output_dir)
        .env("OPENAI_API_KEY", "S5E_HOST_KEY_MUST_NOT_ENTER")
        .output()
        .unwrap();
    let trial_dir = output_dir.join("trials/command/example_write-result/rep-0/trial-0");
    assert!(
        output.status.success(),
        "{}",
        crate::common::eval_failure_diagnostics(
            &trial_dir,
            &output,
            &["S5E_HOST_KEY_MUST_NOT_ENTER"],
        )
    );
    let stdout: Value = serde_json::from_slice(&output.stdout).unwrap();
    let attempt_path = trial_dir.join("trial.json");
    let attempt: Value = serde_json::from_slice(&fs::read(attempt_path).unwrap()).unwrap();
    let plan: Value =
        serde_json::from_slice(&fs::read(output_dir.join("plan.json")).unwrap()).unwrap();
    assert_eq!(stdout["agent_kind"], "external");
    assert_eq!(stdout["capture"], "missing");
    assert_eq!(stdout["model_metrics"], "absent");
    assert_eq!(attempt["counters"], Value::Null);
    assert_eq!(attempt["trajectory"], Value::Null);
    assert_eq!(plan["agent"]["model_binding"], Value::Null);
    assert_eq!(plan["endpoint_profiles"], json!({}));
    assert_eq!(attempt["reward"], stdout["reward"]);
    assert_eq!(attempt["verification"]["kind"], "verified");
    assert!(
        !output_dir
            .join("trials/command/example_write-result/rep-0/trial-0/records.jsonl")
            .exists()
    );
    (stdout, attempt, plan)
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires Docker and alpine:3.20 with git installed at build"]
fn local_git_and_installed_agents_match_recorded_rewards() {
    let _guard = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let golden: Value =
        serde_json::from_str(include_str!("../../fixtures/local_task_rewards.json")).unwrap();
    let root = tempfile::tempdir().unwrap();
    copy_tree(&fixture(), &root.path().join("task"));
    assert_eq!(
        golden["revision"], "1b04ff6f77bd0ceec79925a6d9f7877eefe3f139",
        "the recorded source revision stays pinned"
    );
    let repository = root.path().join("repository");
    copy_tree(&fixture(), &repository.join("task"));
    git(&repository, &["init", "--quiet"]);
    git(&repository, &["add", "task"]);
    git(
        &repository,
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "local run fixture",
        ],
    );
    let revision = git(&repository, &["rev-parse", "HEAD"]);
    // The SPDX-only instruction header changes the fixture's Git identity,
    // not the recorded baseline binary, pinned source revision or reward oracle.
    assert_eq!(
        revision, golden["fixture_revision"],
        "the current fixture must match its pinned source revision"
    );
    // Prove that mechanically rather than asserting it in a comment: strip the
    // header, recommit, and the revision must come back to the pinned
    // value. Without this the link to the recorded rewards is only prose, and a
    // later change could bump `fixture_revision` citing "header only" while
    // quietly altering the tree whose rewards were recorded -- every reward is
    // 1.0, so nothing else here would notice.
    let stripped = root.path().join("stripped");
    copy_tree(&fixture(), &stripped.join("task"));
    let instruction = stripped.join("task/instruction.md");
    let text = fs::read_to_string(&instruction).unwrap();
    let body: String = text
        .split_inclusive('\n')
        .skip_while(|line| !line.trim_end().ends_with("-->"))
        .skip(1)
        .collect();
    assert!(
        !body.is_empty() && body != text,
        "the fixture instruction must carry a strippable SPDX header"
    );
    fs::write(&instruction, &body).unwrap();
    git(&stripped, &["init", "--quiet"]);
    git(&stripped, &["add", "task"]);
    git(
        &stripped,
        &[
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--quiet",
            "-m",
            "local run fixture",
        ],
    );
    assert_eq!(
        git(&stripped, &["rev-parse", "HEAD"]),
        golden["revision"],
        "the current fixture must differ from the recorded one only by its SPDX header"
    );
    let command = json!(["/bin/sh", "-c", "printf result > /work/result.txt"]);
    let (local, attempt, plan) = run_document(
        root.path(),
        json!({ "kind": "local", "path": "task" }),
        Some(command.clone()),
        "in_place",
        None,
    );
    assert_eq!(local["reward"], golden["local_reward"]);
    // A recorded image ID is not a retention lease. Keep the override input
    // under test custody before the next runs rebuild the package-scoped tag.
    // Still pass the immutable ID, not this mutable retention tag, below.
    let retained_image = RetainedImageTag::new(attempt["image_id"].as_str().unwrap());
    assert_eq!(attempt["sandbox"]["verify"], "in_place");
    assert_eq!(attempt["verification_authority"], "live_environment");
    for field in ["base_commit", "base_tree", "patch"] {
        assert!(
            attempt.get(field).is_none(),
            "unexpected {field}: {attempt}"
        );
    }
    assert_eq!(plan["dataset"]["kind"], "local");
    assert!(plan["dataset"].get("image_ledger_sha256").is_none());
    assert!(plan["dataset"].get("lock_sha256").is_none());
    assert_eq!(attempt["artifacts"][0]["trust"], "untrusted");
    let (installed, _, _) = run_document(
        root.path(),
        json!({ "kind": "local", "path": "task" }),
        None,
        "in_place",
        None,
    );
    assert_eq!(installed["reward"], golden["installed_reward"]);

    let (pinned, _, plan) = run_document(
        root.path(),
        json!({ "kind": "git", "repository": "repository", "revision": revision, "path": "task" }),
        Some(command.clone()),
        "authored",
        None,
    );
    assert_eq!(pinned["reward"], golden["git_reward"]);
    assert_eq!(plan["dataset"]["kind"], "git");
    assert_eq!(plan["dataset"]["revision"], revision);
    let (overridden, override_attempt, override_plan) = run_document(
        root.path(),
        json!({ "kind": "local", "path": "task" }),
        Some(command),
        "authored",
        Some(attempt["image_id"].as_str().unwrap()),
    );
    assert_eq!(overridden["reward"], golden["local_reward"]);
    assert_eq!(override_attempt["image_id"], attempt["image_id"]);
    assert_eq!(
        override_plan["dataset"]["sandbox"]["image_provenance"],
        "operator_override_unproven"
    );
    assert!(
        override_plan["dataset"]
            .get("image_ledger_sha256")
            .is_none()
    );
    retained_image.remove();
}

#[test]
fn local_image_provenance_refusals_fire_before_source_or_docker_access() {
    let root = tempfile::tempdir().unwrap();
    {
        let sandbox = json!({ "image_ledger": "absent-ledger.jsonl" });
        let diagnostic = "sandbox.image_ledger is not supported for local/git";
        let config = root.path().join("invalid.yaml");
        fs::write(&config, serde_yaml::to_string(&json!({
            "schema": "aiperf.eval/1", "dataset": { "kind": "local", "path": "SOURCE_MUST_NOT_BE_READ" },
            "agent": { "kind": "external", "command": ["true"] }, "sandbox": sandbox,
        })).unwrap()).unwrap();
        let output = Command::new(exec_binary())
            .args(["eval", "run"])
            .arg(&config)
            .arg("-o")
            .arg(root.path().join("not-created"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(diagnostic), "{stderr}");
        assert!(!stderr.contains("SOURCE_MUST_NOT_BE_READ"), "{stderr}");
        assert!(!root.path().join("not-created").exists());
    }
}

/// The first-run section's file blocks and shell command are executed as authored,
/// not reconstructed from fixture helper defaults.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires Docker and alpine:3.20 with apk build egress"]
fn the_documented_first_run_executes_verbatim() {
    let _guard = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let docs =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../docs/rust/accuracy/agentic-evals.md");
    let markdown = fs::read_to_string(docs).unwrap();
    let section = markdown
        .split_once("## YAML path: run one local task")
        .expect("the docs contain the local-task first-run section")
        .1
        .split_once("## Read the result")
        .expect("the local-task first-run section ends before result interpretation")
        .0;
    let root = tempfile::tempdir().unwrap();
    let mut command = None;
    let mut written = 0;
    let blocks: Vec<_> = section.split("```").collect();
    for (index, block) in blocks.iter().enumerate() {
        if index % 2 == 0 {
            continue;
        }
        let (_, content) = block.split_once('\n').unwrap();
        let first = content.lines().next().unwrap_or("");
        if first.starts_with("aiperf eval run ") {
            command = Some(first.to_owned());
            continue;
        }
        let file = [
            "task.toml",
            "environment/Dockerfile",
            "instruction.md",
            "tests/test.sh",
            "task.yaml",
        ]
        .into_iter()
        .find(|file| {
            let caption = if *file == "task.yaml" {
                "`task.yaml`:".to_owned()
            } else {
                format!("`task/{file}`:")
            };
            blocks[index - 1].contains(&caption)
        });
        if let Some(file) = file {
            let path = if file == "task.yaml" {
                root.path().join(file)
            } else {
                root.path().join("task").join(file)
            };
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, content).unwrap();
            written += 1;
        }
    }
    assert_eq!(
        written, 5,
        "all first-run files must be labelled code blocks"
    );
    let command = command.expect("the docs contain the first-run invocation");
    let output = Command::new(exec_binary())
        .args(command.split_whitespace().skip(1))
        .current_dir(root.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(summary["reward"], 1.0);
    let run_dir = root.path().join(summary["run_dir"].as_str().unwrap());
    let attempt: Value = serde_json::from_slice(
        &fs::read(run_dir.join("trials/command/example_write-result/rep-0/trial-0/trial.json"))
            .unwrap(),
    )
    .unwrap();
    assert_eq!(attempt["reward"], 1.0);
}
