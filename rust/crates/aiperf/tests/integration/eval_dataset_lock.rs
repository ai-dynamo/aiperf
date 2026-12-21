// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval dataset lock --metadata-only` and `aiperf eval dataset
//! inspect` over metadata-only locks (`harbor-dataset-metadata-lock-v1`).

use crate::git_fixture::git;
use std::{fs, process::Command};

use serde_json::{Value, json};

fn registry_with_tasks(count: usize) -> Vec<u8> {
    let tasks = (0..count)
        .map(|index| {
            json!({
                "name": format!("repo__repo-{index}"),
                "git_url": "https://example.invalid/harbor-datasets.git",
                "git_commit_id": "a".repeat(40),
                "path": format!("datasets/swebench-verified/repo__repo-{index}"),
            })
        })
        .collect::<Vec<_>>();
    serde_json::to_vec(&json!([
        {
            "name": "scale-ai/unrelated-family",
            "version": "1.0",
            "description": "x".repeat(13_500_000),
            "tasks": [],
        },
        {
            "name": "swebench-verified",
            "version": "1.0",
            "description": "Synthetic release",
            "tasks": tasks,
        }
    ]))
    .expect("registry JSON")
}

#[test]
fn exact_git_registry_lock_reopens_offline_after_head_moves() {
    let temporary = tempfile::tempdir().expect("test directory");
    let repository = temporary.path().join("registry");
    fs::create_dir(&repository).expect("repository");
    git(&repository, &["init", "--quiet"]);
    let registry = registry_with_tasks(500);
    assert!(registry.len() > 13_000_000 && registry.len() < 16 * 1024 * 1024);
    fs::write(repository.join("registry.json"), registry).expect("registry version one");
    git(&repository, &["add", "registry.json"]);
    git(&repository, &["commit", "--quiet", "-m", "first"]);
    let revision = git(&repository, &["rev-parse", "HEAD"]);
    let lock = temporary.path().join("release-lock.json");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "eval",
        "dataset",
        "lock",
        "--metadata-only",
        "--harbor-dataset",
        "swebench-verified@1.0",
        "--registry-repository",
    ])
    .arg(&repository)
    .args([
        "--registry-url",
        "https://example.invalid/harbor.git",
        "--registry-revision",
        &revision,
        "--output",
    ])
    .arg(&lock)
    .output()
    .expect("resolve lock");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let summary: Value = serde_json::from_slice(&output.stdout).expect("JSON summary");
    assert_eq!(summary["task_count"], 500);
    assert_eq!(summary["name"], "swebench-verified");
    let first_lock = fs::read(&lock).expect("lock bytes");
    let lock_document: Value = serde_json::from_slice(&first_lock).expect("lock document");
    assert_eq!(
        lock_document["members"].as_array().expect("members").len(),
        500
    );

    fs::write(repository.join("registry.json"), registry_with_tasks(1))
        .expect("registry version two");
    git(&repository, &["add", "registry.json"]);
    git(&repository, &["commit", "--quiet", "-m", "moved"]);
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .output()
    .expect("inspect lock");
    assert!(
        inspect.status.success(),
        "{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&inspect.stdout).unwrap(),
        summary
    );
    assert_eq!(fs::read(&lock).unwrap(), first_lock);

    let repeat = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "eval",
        "dataset",
        "lock",
        "--metadata-only",
        "--harbor-dataset",
        "swebench-verified@1.0",
        "--registry-repository",
    ])
    .arg(&repository)
    .args([
        "--registry-url",
        "https://example.invalid/harbor.git",
        "--registry-revision",
        &revision,
        "--output",
    ])
    .arg(&lock)
    .output()
    .expect("repeat resolve");
    assert!(!repeat.status.success());
    assert_eq!(fs::read(&lock).unwrap(), first_lock);

    let mut tampered = lock_document;
    tampered["members"][0]["name"] = json!("changed");
    fs::write(&lock, serde_json::to_vec(&tampered).unwrap()).expect("tamper lock");
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .output()
    .expect("inspect tampered lock");
    assert!(!inspect.status.success());
}

#[test]
fn metadata_lock_rejects_mutable_registry_revision_before_git_access() {
    let temporary = tempfile::tempdir().expect("test directory");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "eval",
        "dataset",
        "lock",
        "--metadata-only",
        "--harbor-dataset",
        "swebench-verified@1.0",
        "--registry-repository",
    ])
    .arg(temporary.path().join("missing"))
    .args([
        "--registry-url",
        "https://example.invalid/harbor.git",
        "--registry-revision",
        "HEAD",
        "--output",
    ])
    .arg(temporary.path().join("lock.json"))
    .output()
    .expect("reject mutable ref");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("full 40- or 64-hex Git commit ID"));
}

#[cfg(unix)]
#[test]
fn metadata_lock_inspect_refuses_symlink() {
    use std::os::unix::fs::symlink;
    let temporary = tempfile::tempdir().expect("test directory");
    let target = temporary.path().join("lock.json");
    fs::write(&target, b"{}").expect("target");
    let link = temporary.path().join("alias.json");
    symlink(&target, &link).expect("symlink");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&link)
    .output()
    .expect("inspect symlink");
    assert!(!output.status.success());
}
