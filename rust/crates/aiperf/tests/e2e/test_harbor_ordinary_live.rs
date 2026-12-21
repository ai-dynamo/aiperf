// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Source-only Harbor `eval dataset` CLI coverage without Docker.
//!
//! These synthetic fixtures prove metadata inspection and source acquisition
//! never read control documents or execute the task, not a scored SWE-bench run.

#![cfg(unix)]

use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::{Path, PathBuf},
    process::Command,
};

use aiperf_eval::model::wire::import::HarborDatasetMetadataLockV1;
use aiperf_eval::source::import::resolve_metadata_lock;
use serde_json::{Value, json};

use crate::common::exec_binary;

const TASK_URL: &str = "https://example.invalid/synthetic-tasks.git";
const PRIVATE_CANARY: &str = "ordinary-live-private-canary";
const MANIFEST: &str = r#"schema_version = "1.0"
[task]
name = "synthetic/ordinary-live"
description = "Synthetic manifest layout, not benchmark content"
[metadata]
fixture = true
[environment]
workdir = "/work"
cpus = 1
memory = "1G"
storage = "10G"
build_timeout_sec = 1800.0
[agent]
timeout_sec = 3.0
[verifier]
timeout_sec = 3.0
"#;

struct Fixture {
    task: PathBuf,
    policy: PathBuf,
    runtime: PathBuf,
    lifecycle: PathBuf,
    bin: PathBuf,
    docker_marker: PathBuf,
}

impl Fixture {
    fn new(root: &Path) -> Self {
        let fixture = Self {
            task: root.join("ordinary-task"),
            policy: root.join("live-policy.toml"),
            runtime: root.join("model-runtime.toml"),
            lifecycle: root.join("lifecycle.json"),
            bin: root.join("bin"),
            docker_marker: root.join("docker-attempted"),
        };
        write_task(&fixture.task, MANIFEST);
        // Poisoned control documents prove source-only commands never read them.
        for path in [&fixture.policy, &fixture.runtime, &fixture.lifecycle] {
            fs::write(path, PRIVATE_CANARY).unwrap();
        }
        fs::create_dir(&fixture.bin).unwrap();
        let docker = fixture.bin.join("docker");
        fs::write(
            &docker,
            "#!/bin/sh\nprintf attempted > \"$AIPERF_ORDINARY_LIVE_DOCKER_TRIPWIRE\"\nexit 91\n",
        )
        .unwrap();
        fs::set_permissions(docker, fs::Permissions::from_mode(0o755)).unwrap();
        fixture
    }

    fn command(&self) -> Command {
        let mut command = Command::new(exec_binary());
        // Only the tripwire is on PATH. No ambient Docker executable can be reached.
        command
            .current_dir(self.task.parent().unwrap())
            .env("PATH", &self.bin)
            .env("AIPERF_ORDINARY_LIVE_DOCKER_TRIPWIRE", &self.docker_marker)
            .env("OPENAI_API_KEY", PRIVATE_CANARY);
        command
    }
}

fn write_task(task: &Path, manifest: &str) {
    fs::create_dir_all(task.join("environment")).unwrap();
    fs::create_dir_all(task.join("tests")).unwrap();
    for (path, bytes) in [
        ("task.toml", manifest),
        ("instruction.md", "Create a synthetic result file.\n"),
        ("environment/Dockerfile", "FROM scratch\nWORKDIR /work\n"),
        ("tests/test.sh", "#!/bin/sh\nexit 0\n"),
    ] {
        fs::write(task.join(path), bytes).unwrap();
    }
}

#[test]
fn metadata_inspection_emits_only_metadata_json_without_docker() {
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(root.path());
    fs::write(&fixture.lifecycle, PRIVATE_CANARY).unwrap();
    fs::write(&fixture.runtime, PRIVATE_CANARY).unwrap();
    let metadata = synthetic_metadata(&"b".repeat(40));
    let lock = root.path().join("metadata-lock.json");
    fs::write(&lock, metadata.to_json_bytes().unwrap()).unwrap();
    let output = fixture
        .command()
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&lock)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let raw: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        raw,
        json!({
            "kind": "harbor-dataset-metadata-lock-v1",
            "name": "synthetic-ordinary-live", "version": "1.0", "task_count": 1,
            "digest": metadata.digest_sha256(), "registry_revision": "a".repeat(40)
        })
    );
    assert!(!fixture.docker_marker.exists());
    assert!(!String::from_utf8_lossy(&output.stdout).contains(PRIVATE_CANARY));
    assert!(!String::from_utf8_lossy(&output.stderr).contains(PRIVATE_CANARY));
}

fn synthetic_metadata(revision: &str) -> HarborDatasetMetadataLockV1 {
    let registry = serde_json::to_vec(&json!([{
        "name": "synthetic-ordinary-live", "version": "1.0", "description": "Synthetic only",
        "tasks": [{"name": "ordinary-task", "git_url": TASK_URL,
            "git_commit_id": revision, "path": "ordinary-task"}]
    }]))
    .unwrap();
    resolve_metadata_lock(
        &registry,
        "https://example.invalid/synthetic-registry.git",
        &"a".repeat(40),
        "synthetic-ordinary-live",
        "1.0",
    )
    .unwrap()
}

#[cfg(target_os = "linux")]
#[test]
fn source_acquire_and_offline_inspect_keep_preparse_and_never_execute_the_task() {
    let root = tempfile::tempdir().unwrap();
    let fixture = Fixture::new(root.path());
    let repository = root.path().join("repository");
    fs::create_dir(&repository).unwrap();
    write_task(&repository.join("ordinary-task"), MANIFEST);
    let git = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .map(|path| path.join("git"))
        .find(|path| path.is_file())
        .expect("installed Git for synthetic pinned-source fixture");
    // The source subcommand needs only Git, not ambient task, model, or Docker executables.
    std::os::unix::fs::symlink(&git, fixture.bin.join("git")).unwrap();
    let run_git = |args: &[&str]| {
        let output = Command::new(&git)
            .arg("-C")
            .arg(&repository)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "synthetic Git fixture failed: {output:?}"
        );
        String::from_utf8(output.stdout).unwrap().trim().to_owned()
    };
    run_git(&["init", "--quiet"]);
    run_git(&["add", "ordinary-task"]);
    run_git(&[
        "-c",
        "user.name=Synthetic Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--quiet",
        "-m",
        "Synthetic task source",
    ]);
    let metadata = synthetic_metadata(&run_git(&["rev-parse", "HEAD"]));
    let lock = root.path().join("metadata-lock.json");
    fs::write(&lock, metadata.to_json_bytes().unwrap()).unwrap();
    fs::write(&fixture.lifecycle, PRIVATE_CANARY).unwrap();
    fs::write(&fixture.runtime, PRIVATE_CANARY).unwrap();
    let artifact = root.path().join("private-source-artifact");
    let acquired = fixture
        .command()
        .args(["eval", "dataset", "acquire", "--lock"])
        .arg(&lock)
        .arg("--repository")
        .arg(format!("{TASK_URL}={}", repository.display()))
        .args([
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
            "--output",
        ])
        .arg(&artifact)
        .output()
        .unwrap();
    assert!(acquired.status.success(), "{acquired:?}");
    assert_eq!(
        fs::read(artifact.join("tasks/00000000/task.toml")).unwrap(),
        MANIFEST.as_bytes()
    );
    fs::remove_file(fixture.bin.join("git")).unwrap();
    fs::remove_dir_all(&repository).unwrap();
    let inspected = fixture
        .command()
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&lock)
        .arg("--artifact")
        .arg(&artifact)
        .output()
        .unwrap();
    assert!(inspected.status.success(), "{inspected:?}");
    let raw: Value = serde_json::from_slice(&inspected.stdout).unwrap();
    assert_eq!(
        raw,
        serde_json::from_slice::<Value>(&acquired.stdout).unwrap()
    );
    assert_eq!(raw.as_object().unwrap().len(), 5);
    assert_eq!(raw["kind"], "harbor-dataset-source-receipt-v1");
    assert_eq!(raw["metadata_lock_sha256"], metadata.digest_sha256());
    assert_eq!(raw["task_count"], 1);
    assert!(raw["total_source_bytes"].as_u64().unwrap() > 0);
    assert!(raw["total_source_entries"].as_u64().unwrap() > 0);
    assert!(!fixture.docker_marker.exists());
    for output in [&acquired, &inspected] {
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stdout.contains(PRIVATE_CANARY));
        assert!(!stderr.contains(PRIVATE_CANARY));
        for forbidden in [
            "reward",
            "verified_score",
            "image_evidence",
            "lifecycle",
            "fixture-model",
        ] {
            assert!(
                raw.get(forbidden).is_none(),
                "source-only output published {forbidden}"
            );
        }
    }
}
