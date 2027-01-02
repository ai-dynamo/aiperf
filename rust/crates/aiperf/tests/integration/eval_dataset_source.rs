// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval dataset acquire --output` (private source-only staging) and
//! `aiperf eval dataset inspect --artifact` over metadata-only locks.

#![cfg(target_os = "linux")]

use crate::git_fixture::git;
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn commit(repository: &Path, message: &str) -> String {
    git(repository, &["add", "."]);
    git(repository, &["commit", "--quiet", "-m", message]);
    git(repository, &["rev-parse", "HEAD"])
}

fn cli(args: &[&str], paths: &[&Path]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args(args);
    for path in paths {
        command.arg(path);
    }
    command.output().unwrap()
}

fn fixture(root: &Path, second_valid: bool) -> (PathBuf, PathBuf, String) {
    fixture_with_url(root, second_valid, "https://example.invalid/tasks.git")
}

fn fixture_with_url(root: &Path, second_valid: bool, git_url: &str) -> (PathBuf, PathBuf, String) {
    let tasks = root.join("tasks-repository");
    let registry = root.join("registry-repository");
    fs::create_dir(&tasks).unwrap();
    fs::create_dir(&registry).unwrap();
    git(&tasks, &["init", "--quiet"]);
    git(&registry, &["init", "--quiet"]);
    for index in 0..2 {
        let directory = tasks.join(format!("task-{index}"));
        fs::create_dir(&directory).unwrap();
        if index == 0 || second_valid {
            fs::write(
                directory.join("task.toml"),
                format!("schema_version = \"1.0\"\n[task]\nname = \"fixture/{index}\"\n"),
            )
            .unwrap();
        } else {
            fs::write(directory.join("not-task.txt"), "missing manifest").unwrap();
        }
        fs::write(directory.join("gold.txt"), format!("private-{index}")).unwrap();
        fs::write(directory.join(".gitattributes"), "gold.txt export-ignore\n").unwrap();
    }
    let revision = commit(&tasks, "original tasks");
    let release = json!([{"name":"swebench-verified", "version":"1.0", "description":"fixture", "tasks": (0..2).map(|index| json!({"name":format!("task-{index}"), "git_url":git_url, "git_commit_id": revision, "path":format!("task-{index}")})).collect::<Vec<_>>()}]);
    fs::write(
        registry.join("registry.json"),
        serde_json::to_vec(&release).unwrap(),
    )
    .unwrap();
    let registry_revision = commit(&registry, "registry");
    let lock = root.join("lock.json");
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
    .arg(&registry)
    .args([
        "--registry-url",
        "https://example.invalid/registry.git",
        "--registry-revision",
        &registry_revision,
        "--output",
    ])
    .arg(&lock)
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    (tasks, lock, revision)
}

fn acquire(root: &Path, tasks: &Path, lock: &Path, artifact: &Path) -> Output {
    let mapping = format!("https://example.invalid/tasks.git={}", tasks.display());
    let _ = root;
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "acquire", "--lock"])
    .arg(lock)
    .args([
        "--repository",
        &mapping,
        "--max-source-bytes",
        "1048576",
        "--max-source-entries",
        "100",
        "--output",
    ])
    .arg(artifact)
    .output()
    .unwrap()
}

#[test]
fn large_metadata_and_receipts_stage_and_reopen_without_fixed_byte_caps() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, revision) = fixture(root.path(), true);
    let registry = root.path().join("registry-repository");
    let padding = "n".repeat(2 * 1024 * 1024 + 1);
    let release = json!([{
        "name": "swebench-verified", "version": "1.0", "description": "large labels",
        "tasks": (0..2).map(|index| json!({
            "name": format!("{index}{padding}"), "git_url": "https://example.invalid/tasks.git",
            "git_commit_id": revision, "path": format!("task-{index}")
        })).collect::<Vec<_>>()
    }]);
    fs::write(
        registry.join("registry.json"),
        serde_json::to_vec(&release).unwrap(),
    )
    .unwrap();
    let registry_revision = commit(&registry, "large metadata labels");
    fs::remove_file(&lock).unwrap();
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
    .arg(&registry)
    .args([
        "--registry-url",
        "https://example.invalid/registry.git",
        "--registry-revision",
        &registry_revision,
        "--output",
    ])
    .arg(&lock)
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(fs::metadata(&lock).unwrap().len() > 4 * 1024 * 1024);
    let artifact = root.path().join("large-sources");
    let acquired = acquire(root.path(), &tasks, &lock, &artifact);
    assert!(
        acquired.status.success(),
        "{}",
        String::from_utf8_lossy(&acquired.stderr)
    );
    assert!(fs::metadata(artifact.join("receipt.json")).unwrap().len() > 4 * 1024 * 1024);
    assert_eq!(
        fs::read(artifact.join("metadata-lock.json")).unwrap(),
        fs::read(&lock).unwrap()
    );
    let inspected = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(
        inspected.status.success(),
        "{}",
        String::from_utf8_lossy(&inspected.stderr)
    );
    assert_eq!(inspected.stdout, acquired.stdout);
}

#[test]
fn existing_output_is_refused_before_source_access() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), true);
    let artifact = root.path().join("already-published");
    fs::create_dir(&artifact).unwrap();
    fs::write(artifact.join("retained"), b"existing publication").unwrap();
    fs::rename(&tasks, root.path().join("unavailable-source")).unwrap();
    let entries = fs::read_dir(root.path()).unwrap().count();
    let output = acquire(root.path(), &tasks, &lock, &artifact);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(&artifact.display().to_string()), "{stderr}");
    assert!(
        stderr.contains("already exists or cannot be inspected"),
        "{stderr}"
    );
    assert!(stderr.contains("different --output directory"), "{stderr}");
    assert_eq!(
        fs::read(artifact.join("retained")).unwrap(),
        b"existing publication"
    );
    assert_eq!(fs::read_dir(root.path()).unwrap().count(), entries);
}

#[test]
fn two_tasks_reopen_offline_after_head_moves_and_reject_tampering() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), true);
    let artifact = root.path().join("private-sources");
    let output = acquire(root.path(), &tasks, &lock, &artifact);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&output.stdout).unwrap()["task_count"],
        2
    );
    assert_eq!(
        fs::read(artifact.join("tasks/00000001/gold.txt")).unwrap(),
        b"private-1"
    );
    fs::write(tasks.join("task-0/gold.txt"), "moved head").unwrap();
    commit(&tasks, "moved HEAD");
    // Without --artifact, inspection validates the lock alone; no checkout is
    // consulted during inspection either way.
    let inspect = cli(&["eval", "dataset", "inspect", "--lock"], &[&lock]);
    assert!(inspect.status.success());
    assert_eq!(
        serde_json::from_slice::<Value>(&inspect.stdout).unwrap()["kind"],
        "harbor-dataset-metadata-lock-v1"
    );
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(
        inspect.status.success(),
        "{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    assert_eq!(inspect.stdout, output.stdout);
    let repeat = acquire(root.path(), &tasks, &lock, &artifact);
    assert_eq!(repeat.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&repeat.stderr);
    assert!(stderr.contains(&artifact.display().to_string()), "{stderr}");
    assert_eq!(
        fs::read(artifact.join("tasks/00000000/gold.txt")).unwrap(),
        b"private-0"
    );
    fs::rename(&tasks, root.path().join("unavailable-task-checkout")).unwrap();
    fs::rename(
        root.path().join("registry-repository"),
        root.path().join("unavailable-registry-checkout"),
    )
    .unwrap();
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(
        inspect.status.success(),
        "{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    assert_eq!(inspect.stdout, output.stdout);
    let receipt_path = artifact.join("receipt.json");
    let original_receipt = fs::read(&receipt_path).unwrap();
    let receipt: Value = serde_json::from_slice(&original_receipt).unwrap();
    let mut wrong_usage = receipt.clone();
    wrong_usage["members"][1]["source_bytes"] = json!(9999);
    let mut unknown_field = receipt.clone();
    unknown_field["unexpected"] = json!(true);
    let mut unknown_member_field = receipt.clone();
    unknown_member_field["members"][0]["unexpected"] = json!(true);
    let mut reordered = receipt;
    reordered["members"].as_array_mut().unwrap().reverse();
    for tampered in [wrong_usage, unknown_field, unknown_member_field, reordered] {
        fs::write(&receipt_path, serde_json::to_vec(&tampered).unwrap()).unwrap();
        let inspect = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&lock)
        .arg("--artifact")
        .arg(&artifact)
        .output()
        .unwrap();
        assert!(!inspect.status.success());
    }
    fs::write(&receipt_path, original_receipt).unwrap();
    fs::write(artifact.join("tasks/00000001/gold.txt"), "tampered").unwrap();
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(!inspect.status.success());
}

#[test]
fn locked_url_and_checkout_path_may_both_contain_equals() {
    let root = tempfile::tempdir().unwrap();
    let url = "https://example.invalid/tasks=release.git";
    let (tasks, lock, _) = fixture_with_url(root.path(), true, url);
    let checkout = root.path().join("checkout=local");
    fs::rename(&tasks, &checkout).unwrap();
    let mapping = format!("{url}={}", checkout.display());
    let artifact = root.path().join("private-sources");
    let acquired = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "acquire", "--lock"])
    .arg(&lock)
    .args([
        "--repository",
        &mapping,
        "--max-source-bytes",
        "1048576",
        "--max-source-entries",
        "100",
        "--output",
    ])
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(
        acquired.status.success(),
        "{}",
        String::from_utf8_lossy(&acquired.stderr)
    );
    let receipt: Value =
        serde_json::from_slice(&fs::read(artifact.join("receipt.json")).unwrap()).unwrap();
    assert_eq!(receipt["members"][0]["git_url"], url);
    assert_eq!(
        fs::read(artifact.join("tasks/00000001/gold.txt")).unwrap(),
        b"private-1"
    );
    let inspected = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(
        inspected.status.success(),
        "{}",
        String::from_utf8_lossy(&inspected.stderr)
    );
    assert_eq!(inspected.stdout, acquired.stdout);
}

#[test]
fn acquire_and_inspect_fix_private_task_modes_independently_of_child_umask() {
    use std::os::unix::{fs::PermissionsExt, process::CommandExt};

    fn output_with_umask(command: &mut Command, mask: libc::mode_t) -> Output {
        // SAFETY: this child-only callback invokes only async-signal-safe umask;
        // it allocates nothing and neither changes the parent nor acquires locks.
        unsafe {
            command.pre_exec(move || {
                libc::umask(mask);
                Ok(())
            });
        }
        command.output().unwrap()
    }

    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), true);
    let mapping = format!("https://example.invalid/tasks.git={}", tasks.display());
    for mask in [0o002, 0o000] {
        let artifact = root.path().join(format!("umask-{mask:03o}"));
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["eval", "dataset", "acquire", "--lock"])
            .arg(&lock)
            .args([
                "--repository",
                &mapping,
                "--max-source-bytes",
                "1048576",
                "--max-source-entries",
                "100",
                "--output",
            ])
            .arg(&artifact);
        let acquired = output_with_umask(&mut command, mask);
        assert!(
            acquired.status.success(),
            "{}",
            String::from_utf8_lossy(&acquired.stderr)
        );
        for directory in ["tasks/00000000", "tasks/00000001"] {
            assert_eq!(
                fs::metadata(artifact.join(directory))
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
        let mut inspect = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        inspect
            .args(["eval", "dataset", "inspect", "--lock"])
            .arg(&lock)
            .arg("--artifact")
            .arg(&artifact);
        let inspected = output_with_umask(&mut inspect, mask);
        assert!(
            inspected.status.success(),
            "{}",
            String::from_utf8_lossy(&inspected.stderr)
        );
        assert_eq!(inspected.stdout, acquired.stdout);
    }
}

#[test]
fn local_git_attributes_cannot_change_pinned_source_artifacts() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, revision) = fixture(root.path(), true);
    let first = root.path().join("first");
    let baseline = acquire(root.path(), &tasks, &lock, &first);
    assert!(
        baseline.status.success(),
        "{}",
        String::from_utf8_lossy(&baseline.stderr)
    );
    fs::write(
        tasks.join(".git/info/attributes"),
        "gold.txt export-ignore\ntask.toml export-ignore\n",
    )
    .unwrap();
    assert_eq!(git(&tasks, &["rev-parse", "HEAD"]), revision);
    let second = root.path().join("second");
    let repeated = acquire(root.path(), &tasks, &lock, &second);
    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    assert_eq!(repeated.stdout, baseline.stdout);
    assert_eq!(
        fs::read(first.join("receipt.json")).unwrap(),
        fs::read(second.join("receipt.json")).unwrap()
    );
    assert_eq!(
        fs::read(second.join("tasks/00000001/gold.txt")).unwrap(),
        b"private-1"
    );
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&second)
    .output()
    .unwrap();
    assert!(
        inspect.status.success(),
        "{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    assert_eq!(inspect.stdout, baseline.stdout);
}

#[test]
fn second_task_failure_does_not_publish_partial_artifact() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), false);
    let artifact = root.path().join("private-sources");
    let output = acquire(root.path(), &tasks, &lock, &artifact);
    assert!(!output.status.success());
    assert!(!artifact.exists());
    assert_eq!(
        fs::read_dir(root.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                aiperf_core::fsio::staging_name::is_staging_name(
                    &entry.file_name().to_string_lossy(),
                    "aiperf-source",
                )
            })
            .count(),
        0
    );
}

#[test]
fn second_task_aggregate_limit_failure_cleans_staging() {
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), true);
    let output = root.path().join("private-sources");
    let mapping = format!("https://example.invalid/tasks.git={}", tasks.display());
    let result = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "acquire", "--lock"])
    .arg(&lock)
    .args([
        "--repository",
        &mapping,
        "--max-source-bytes",
        "1048576",
        "--max-source-entries",
        "3",
        "--output",
    ])
    .arg(&output)
    .output()
    .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("release source budget exceeded"));
    assert!(!output.exists());
    assert_eq!(
        fs::read_dir(root.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| {
                aiperf_core::fsio::staging_name::is_staging_name(
                    &entry.file_name().to_string_lossy(),
                    "aiperf-source",
                )
            })
            .count(),
        0
    );
}

#[test]
fn inspection_refuses_group_or_other_access_to_private_artifact_root() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), true);
    let artifact = root.path().join("private-sources");
    assert!(
        acquire(root.path(), &tasks, &lock, &artifact)
            .status
            .success()
    );
    for mode in [0o755, 0o711, 0o750] {
        fs::set_permissions(&artifact, fs::Permissions::from_mode(mode)).unwrap();
        let inspect = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["eval", "dataset", "inspect", "--lock"])
        .arg(&lock)
        .arg("--artifact")
        .arg(&artifact)
        .output()
        .unwrap();
        assert!(!inspect.status.success());
        assert!(String::from_utf8_lossy(&inspect.stderr).contains("caller-owned and private"));
    }
    fs::set_permissions(&artifact, fs::Permissions::from_mode(0o700)).unwrap();
    let inspect = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["eval", "dataset", "inspect", "--lock"])
    .arg(&lock)
    .arg("--artifact")
    .arg(&artifact)
    .output()
    .unwrap();
    assert!(
        inspect.status.success(),
        "{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
}

#[cfg(unix)]
#[test]
fn symlink_and_world_writable_parent_are_refused() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let root = tempfile::tempdir().unwrap();
    let (tasks, lock, _) = fixture(root.path(), true);
    let exposed = root.path().join("exposed");
    fs::create_dir(&exposed).unwrap();
    fs::set_permissions(&exposed, fs::Permissions::from_mode(0o777)).unwrap();
    assert!(
        !acquire(root.path(), &tasks, &lock, &exposed.join("artifact"))
            .status
            .success()
    );
    let artifact = root.path().join("artifact");
    symlink(&exposed, &artifact).unwrap();
    assert!(
        !acquire(root.path(), &tasks, &lock, &artifact)
            .status
            .success()
    );
}
