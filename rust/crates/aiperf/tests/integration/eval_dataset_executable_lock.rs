// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval dataset lock` (executable `harbor-dataset-lock-v1` locks),
//! `aiperf eval dataset acquire` (re-acquisition and re-verification) and
//! `aiperf eval dataset inspect` (offline validation and selection
//! previews): deterministic native CLI creation/reuse/refusal coverage; no
//! Docker or model is required.

#![cfg(target_os = "linux")]

use crate::git_fixture::git;
use std::{
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    path::{Path, PathBuf},
    process::{Command, Output},
};

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::model::wire::import::{HarborDatasetLockV1, HarborDatasetMemberV1};
use aiperf_eval::source::import::{
    HarborImporter, HarborSource, NativeSourceAcquirer, SourceAcquirer,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const TASK_URL: &str = "https://example.invalid/tasks=release.git";
const REGISTRY_URL: &str = "https://example.invalid/registry.git";
const NAMES: [&str; 2] = ["zeta", "alpha"];
const MANIFEST: &str = "schema_version = '1.0'\n[agent]\ntimeout_sec = 30\n[verifier]\ntimeout_sec = 10\n[environment]\nworkdir = '/work'\nnetwork = 'no-network'\n";

fn commit(repository: &Path, paths: &[&str], message: &str) -> String {
    let mut args = vec!["add", "--"];
    args.extend_from_slice(paths);
    git(repository, &args);
    git(
        repository,
        &[
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            message,
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

struct Fixture {
    root: tempfile::TempDir,
    tasks: PathBuf,
    registry: PathBuf,
    task_revision: String,
    registry_revision: String,
    lock: PathBuf,
}

impl Fixture {
    fn new(valid_second: bool) -> Self {
        let root = tempfile::tempdir().unwrap();
        let tasks = root.path().join("tasks checkout=local");
        let registry = root.path().join("registry");
        for repository in [&tasks, &registry] {
            fs::create_dir(repository).unwrap();
            git(repository, &["init", "--quiet", "--object-format=sha1"]);
        }
        for (index, name) in NAMES.iter().enumerate() {
            let task = tasks.join("tasks").join(name);
            fs::create_dir_all(task.join("environment")).unwrap();
            fs::create_dir_all(task.join("tests")).unwrap();
            fs::write(
                task.join("task.toml"),
                if index == 1 && !valid_second {
                    // Harbor ignores unknown fields; use genuinely malformed TOML.
                    "[environment\n"
                } else {
                    MANIFEST
                },
            )
            .unwrap();
            fs::write(
                task.join("instruction.md"),
                format!("Solve synthetic task {name}.\n"),
            )
            .unwrap();
            fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n").unwrap();
            fs::write(
                task.join("tests/test.sh"),
                "#!/bin/sh\nprintf '{\"reward\":1}' > /logs/verifier/reward.json\n",
            )
            .unwrap();
            fs::set_permissions(
                task.join("tests/test.sh"),
                fs::Permissions::from_mode(0o755),
            )
            .unwrap();
            fs::write(
                task.join("private.txt"),
                format!("private-source-{index}\n"),
            )
            .unwrap();
        }
        let task_revision = commit(&tasks, &["tasks"], "standard tasks");
        let releases = json!([{
            "name": "synthetic", "version": "1.0", "description": "CLI fixture only",
            "tasks": NAMES.iter().map(|name| json!({
                "name": name, "git_url": TASK_URL, "git_commit_id": task_revision,
                "path": format!("tasks/{name}")
            })).collect::<Vec<_>>()
        }]);
        fs::write(
            registry.join("registry.json"),
            serde_json::to_vec(&releases).unwrap(),
        )
        .unwrap();
        let registry_revision = commit(&registry, &["registry.json"], "registry");
        let lock = root.path().join("lock.json");
        Self {
            root,
            tasks,
            registry,
            task_revision,
            registry_revision,
            lock,
        }
    }

    /// `eval dataset lock` creating the fixture's lock (`create`), or `eval
    /// dataset acquire` re-verifying it, with the task repository mapped.
    fn command(&self, create: bool) -> Command {
        let mut command = self.unmapped_command(create);
        command.args([
            "--repository",
            &format!("{TASK_URL}={}", self.tasks.display()),
        ]);
        command
    }

    fn unmapped_command(&self, create: bool) -> Command {
        let mut command = self.bare_command(create);
        command.args([
            "--max-source-bytes",
            "1048576",
            "--max-source-entries",
            "100",
        ]);
        command
    }

    /// The lock or acquire command over the fixture's lock, with no budgets
    /// or mappings.
    fn bare_command(&self, create: bool) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command.current_dir(self.root.path());
        if create {
            command
                .args(["eval", "dataset", "lock", "-o"])
                .arg(&self.lock);
            self.creation_inputs(&mut command);
        } else {
            command
                .args(["eval", "dataset", "acquire", "--lock"])
                .arg(&self.lock);
        }
        // If acquisition accidentally reaches a sandbox, it cannot use the caller's Docker daemon.
        command.env(
            "DOCKER_HOST",
            "unix:///nonexistent/aiperf-acquisition-must-not-use-docker.sock",
        );
        command
    }

    fn creation_inputs(&self, command: &mut Command) {
        command
            .args(["--harbor-dataset", "synthetic@1.0", "--registry-repository"])
            .arg(&self.registry)
            .args([
                "--registry-url",
                REGISTRY_URL,
                "--registry-revision",
                &self.registry_revision,
            ]);
    }

    /// Creates the lock and returns the command's summary.
    fn acquire(&self) -> Value {
        success(self.command(true).output().unwrap())
    }

    /// `eval dataset lock --metadata-only` writing a metadata-only lock
    /// beside the executable one.
    fn metadata_lock(&self) -> PathBuf {
        let path = self.root.path().join("metadata-lock.json");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command.current_dir(self.root.path());
        command
            .args(["eval", "dataset", "lock", "--metadata-only", "-o"])
            .arg(&path);
        self.creation_inputs(&mut command);
        success(command.output().unwrap());
        path
    }

    /// `eval dataset inspect` over the fixture's lock.
    fn inspect(&self) -> Command {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .current_dir(self.root.path())
            .args(["eval", "dataset", "inspect", "--lock"])
            .arg(&self.lock);
        command
    }

    fn lock_bytes(&self) -> Vec<u8> {
        fs::read(&self.lock).unwrap()
    }

    fn assert_no_run_artifacts(&self) {
        for entry in fs::read_dir(self.root.path()).unwrap() {
            let name = entry.unwrap().file_name();
            let name = name.to_string_lossy();
            assert!(
                matches!(
                    name.as_ref(),
                    "tasks checkout=local" | "registry" | "lock.json"
                ) || name == "registry-unavailable",
                "unexpected output {name}"
            );
        }
    }
}

fn success(output: Output) -> Value {
    assert!(
        output.status.success(),
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("entire stdout is one JSON document")
}

fn refuses(output: Output, message: &str) {
    assert!(
        !output.status.success(),
        "unexpected success: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(output.stdout.is_empty(), "refusal emitted success JSON");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(message),
        "expected {message:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn executable_lock_consumes_root_task_export_attributes_and_contained_links() {
    let mut fixture = Fixture::new(true);
    let task = fixture.tasks.join("tasks/zeta");
    for name in [
        "task.toml",
        "instruction.md",
        "environment",
        "tests",
        "private.txt",
    ] {
        fs::rename(task.join(name), fixture.tasks.join(name)).unwrap();
    }
    fs::write(
        fixture.tasks.join(".gitattributes"),
        "task.toml export-ignore\nprivate.txt export-ignore\ninstruction.md export-subst\n",
    )
    .unwrap();
    fs::write(
        fixture.tasks.join("instruction.md"),
        "Keep $Format:%H$ literal.\n",
    )
    .unwrap();
    symlink("private.txt", fixture.tasks.join("alias.txt")).unwrap();
    symlink("tests", fixture.tasks.join("verifier-copy")).unwrap();
    fixture.task_revision = commit(&fixture.tasks, &["."], "root task with contained links");
    let mut registry: Value =
        serde_json::from_slice(&fs::read(fixture.registry.join("registry.json")).unwrap()).unwrap();
    for member in registry[0]["tasks"].as_array_mut().unwrap() {
        member["git_commit_id"] = json!(fixture.task_revision);
    }
    registry[0]["tasks"][0]["path"] = json!(".");
    let mut root_alias = registry[0]["tasks"][0].clone();
    root_alias["name"] = json!("root-alias");
    registry[0]["tasks"]
        .as_array_mut()
        .unwrap()
        .push(root_alias);
    fs::write(
        fixture.registry.join("registry.json"),
        serde_json::to_vec(&registry).unwrap(),
    )
    .unwrap();
    fixture.registry_revision = commit(&fixture.registry, &["registry.json"], "root membership");

    let summary = fixture.acquire();
    let lock_bytes = fixture.lock_bytes();
    let lock = HarborDatasetLockV1::from_json_bytes(&lock_bytes).unwrap();
    assert_eq!(summary["member_count"], 3);
    assert_eq!(
        lock.members()[0].normalized_package_digest,
        lock.members()[2].normalized_package_digest
    );
    let root_name = lock.metadata().members()[0].default_task_name();
    assert_ne!(root_name, "zeta");
    assert_ne!(root_name, "root-alias");
    let source = HarborSource::pinned_git(
        fixture.tasks.to_str().unwrap(),
        &fixture.task_revision,
        "./task.toml",
    )
    .unwrap();
    let raw = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    assert_eq!(lock.members()[0].source_digest, raw.source_digest());
    assert_eq!(raw.read("alias.txt").unwrap(), b"private-source-0\n");
    assert_eq!(
        raw.read("instruction.md").unwrap(),
        b"Keep $Format:%H$ literal.\n"
    );

    let imported = HarborImporter::import_acquired(&source, raw, Some(&root_name)).unwrap();
    assert_eq!(imported.package.id(), root_name);
    assert_eq!(
        imported.report.normalized_digest,
        lock.members()[0].normalized_package_digest
    );
    let relocated = fixture.root.path().join("renamed checkout");
    fs::rename(&fixture.tasks, &relocated).unwrap();
    fixture.tasks = relocated;
    let reacquired = success(fixture.command(false).output().unwrap());
    assert_eq!(
        reacquired["dataset_lock_sha256"],
        summary["dataset_lock_sha256"]
    );
    let artifact = fixture.root.path().join("source-artifact");
    success(
        fixture
            .command(false)
            .arg("--output")
            .arg(&artifact)
            .output()
            .unwrap(),
    );
    let retained = artifact.join("tasks/00000000");
    assert_eq!(
        fs::read(retained.join("task.toml")).unwrap(),
        MANIFEST.as_bytes()
    );
    assert_eq!(
        fs::read(retained.join("alias.txt")).unwrap(),
        b"private-source-0\n"
    );
    assert_eq!(
        fs::read(retained.join("verifier-copy/test.sh")).unwrap(),
        fs::read(retained.join("tests/test.sh")).unwrap()
    );
    assert!(
        !fs::symlink_metadata(retained.join("verifier-copy"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fixture.lock_bytes(), lock_bytes);
}

#[test]
fn creates_calculated_two_member_lock_and_reacquires_original_commits_offline() {
    let fixture = Fixture::new(true);
    let summary = fixture.acquire();
    let bytes = fixture.lock_bytes();
    let lock = HarborDatasetLockV1::from_json_bytes(&bytes).unwrap();
    assert_eq!(summary["kind"], "harbor-dataset-lock-v1");
    assert_eq!(summary["dataset_lock_sha256"], lock.digest_sha256());
    assert_eq!(summary["member_count"], 2);
    assert_eq!(
        summary["metadata_lock_sha256"],
        lock.metadata().digest_sha256()
    );
    assert_eq!(summary["name"], "synthetic");
    assert_eq!(summary["version"], "1.0");
    assert_eq!(summary["registry_revision"], fixture.registry_revision);
    assert_eq!(
        fs::metadata(&fixture.lock).unwrap().permissions().mode() & 0o777,
        0o600
    );
    for (ordinal, member) in lock.members().iter().enumerate() {
        assert_eq!(member.ordinal, ordinal as u32);
        assert_eq!(member.name, NAMES[ordinal]);
        let source = HarborSource::pinned_git(
            fixture.tasks.to_str().unwrap(),
            &fixture.task_revision,
            format!("tasks/{}/task.toml", member.name),
        )
        .unwrap();
        let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&source)
            .unwrap();
        assert!(imported.package.native_graph().is_none());
        assert!(imported.package.is_standard_directory());
        // This fixture has no ignore patterns: Harbor's four participating regular files are
        // hashed in lexical path order; private.txt participates only in the raw source digest.
        let mut harbor_hash = Sha256::new();
        for path in [
            "environment/Dockerfile",
            "instruction.md",
            "task.toml",
            "tests/test.sh",
        ] {
            harbor_hash.update(path.as_bytes());
            harbor_hash.update([0]);
            harbor_hash.update(
                format!(
                    "{:x}",
                    Sha256::digest(
                        fs::read(fixture.tasks.join("tasks").join(&member.name).join(path))
                            .unwrap()
                    )
                )
                .as_bytes(),
            );
            harbor_hash.update(b"\n");
        }
        assert_eq!(
            member.harbor_sha256,
            format!("{:x}", harbor_hash.finalize())
        );
        assert_eq!(member.source_digest, acquired.source_digest());
        assert_eq!(member.source_digest, imported.report.source_digest);
        assert_eq!(
            member.normalized_package_digest,
            imported.report.normalized_digest
        );
        assert_eq!(
            lock.metadata().members()[ordinal].git_commit_id(),
            fixture.task_revision
        );
    }
    fs::write(
        fixture.tasks.join("tasks/zeta/instruction.md"),
        "Moved checkout and HEAD\n",
    )
    .unwrap();
    assert_ne!(
        commit(&fixture.tasks, &["tasks"], "moved tasks"),
        fixture.task_revision
    );
    fs::write(fixture.registry.join("registry.json"), b"[]").unwrap();
    commit(&fixture.registry, &["registry.json"], "moved registry");
    fs::rename(
        &fixture.registry,
        fixture.root.path().join("registry-unavailable"),
    )
    .unwrap();
    let mut reacquired = success(fixture.command(false).output().unwrap());
    assert_eq!(
        reacquired
            .as_object_mut()
            .unwrap()
            .remove("verified_members"),
        Some(json!(2))
    );
    assert_eq!(reacquired, summary);
    assert_eq!(
        fixture.lock_bytes(),
        bytes,
        "reacquisition must not rewrite the lock"
    );
    assert!(
        !serde_json::to_string(&summary)
            .unwrap()
            .contains("private-source")
    );
    fixture.assert_no_run_artifacts();
}

/// `inspect` previews a selection of an executable lock offline: exact names
/// (in any order) keep upstream order, and a lock-seeded sample is stable.
#[test]
fn exact_name_filter_and_lock_seeded_sample_preserve_upstream_order() {
    let fixture = Fixture::new(true);
    fixture.acquire();
    let bytes = fixture.lock_bytes();
    let preview = |args: &[&str]| success(fixture.inspect().args(args).output().unwrap());
    let all = preview(&[]);
    assert_eq!(all["selection"]["ordinals"], json!([0, 1]));
    assert_ne!(
        all["selection"]["digest_sha256"],
        all["dataset_lock_sha256"]
    );
    assert_eq!(preview(&["--task", "alpha", "--task", "zeta"]), all);
    let subset = preview(&["--task", "alpha"]);
    assert_eq!(subset["member_count"], 2);
    assert_eq!(subset["selection"]["ordinals"], json!([1]));
    assert_ne!(
        subset["selection"]["digest_sha256"],
        all["selection"]["digest_sha256"]
    );
    assert_eq!(subset["dataset_lock_sha256"], all["dataset_lock_sha256"]);
    assert_eq!(
        preview(&["--task", "alpha", "--task", "alpha"]),
        subset,
        "repeated name filters are idempotent, not duplicate membership"
    );
    let sampled = preview(&["--sample", "1"]);
    assert_eq!(
        sampled["selection"]["ordinals"].as_array().unwrap().len(),
        1
    );
    assert_eq!(
        preview(&["--task", "alpha", "--task", "zeta", "--sample", "1"]),
        sampled
    );
    for args in [
        vec!["--task", "unknown"],
        vec!["--sample", "0"],
        vec!["--sample", "3"],
        vec!["--task", "alpha", "--sample", "2"],
    ] {
        let message = if args.contains(&"--sample") {
            "dataset sample count"
        } else {
            "unknown dataset task"
        };
        refuses(fixture.inspect().args(args).output().unwrap(), message);
        assert_eq!(fixture.lock_bytes(), bytes);
    }
}

#[test]
fn an_invalid_member_prevents_lock_publication() {
    let fixture = Fixture::new(false);
    let output = fixture.command(true).output().unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(
        !fixture.lock.exists(),
        "a valid first member cannot hide an invalid second package"
    );
    fixture.assert_no_run_artifacts();
}

#[test]
fn aggregate_budgets_cover_every_member_for_creation_and_reacquisition() {
    let fixture = Fixture::new(true);
    let usages = NAMES
        .iter()
        .map(|name| {
            let source = HarborSource::pinned_git(
                fixture.tasks.to_str().unwrap(),
                &fixture.task_revision,
                format!("tasks/{name}/task.toml"),
            )
            .unwrap();
            NativeSourceAcquirer
                .acquire_artifact(&source)
                .unwrap()
                .source_usage()
        })
        .collect::<Vec<_>>();
    let bytes = usages.iter().map(|usage| usage.0).sum::<u64>();
    let entries = usages.iter().map(|usage| usage.1).sum::<usize>();
    // A fresh command avoids clap duplicate-option errors when changing the explicit budgets.
    let bounded = |create: bool, byte_limit: u64, entry_limit: usize| {
        fixture
            .bare_command(create)
            .args([
                "--max-source-bytes",
                &byte_limit.to_string(),
                "--max-source-entries",
                &entry_limit.to_string(),
                "--repository",
                &format!("{TASK_URL}={}", fixture.tasks.display()),
            ])
            .output()
            .unwrap()
    };
    for (byte_limit, entry_limit) in [(bytes - 1, entries), (bytes, entries - 1)] {
        assert!(byte_limit >= usages[0].0 && entry_limit >= usages[0].1);
        refuses(
            bounded(true, byte_limit, entry_limit),
            "release source budget exceeded",
        );
        assert!(!fixture.lock.exists());
    }
    let summary = success(bounded(true, bytes, entries));
    assert_eq!(summary["member_count"], 2);
    let lock = fixture.lock_bytes();
    for (byte_limit, entry_limit) in [(bytes - 1, entries), (bytes, entries - 1)] {
        refuses(
            bounded(false, byte_limit, entry_limit),
            "release source budget exceeded",
        );
        assert_eq!(fixture.lock_bytes(), lock);
    }
    fixture.assert_no_run_artifacts();
}

#[test]
fn zero_source_budgets_refuse_before_lock_or_git_reads() {
    let fixture = Fixture::new(true);
    let guard = fixture.root.path().join("git-guard");
    fs::create_dir(&guard).unwrap();
    fs::write(
        guard.join("git"),
        "#!/bin/sh\nprintf invoked > \"$AIPERF_TEST_GIT_LOG\"\nexit 99\n",
    )
    .unwrap();
    fs::set_permissions(guard.join("git"), fs::Permissions::from_mode(0o700)).unwrap();
    let log = fixture.root.path().join("git-called");
    let bounded = |create, bytes: u64, entries: usize| {
        fixture
            .bare_command(create)
            .args([
                "--max-source-bytes",
                &bytes.to_string(),
                "--max-source-entries",
                &entries.to_string(),
            ])
            .env("PATH", &guard)
            .env("AIPERF_TEST_GIT_LOG", &log)
            .output()
            .unwrap()
    };
    let invalid = [(0, 100), (1048576, 0), (0, 0)];
    for (bytes, entries) in invalid {
        refuses(
            bounded(true, bytes, entries),
            "source limits must be positive",
        );
        assert!(!fixture.lock.exists());
        assert!(
            !log.exists(),
            "budgets must refuse before any Git invocation"
        );
    }
    fixture.acquire();
    let original = fixture.lock_bytes();
    for (bytes, entries) in invalid {
        refuses(
            bounded(false, bytes, entries),
            "source limits must be positive",
        );
        assert_eq!(fixture.lock_bytes(), original);
        assert!(!log.exists());
    }
    // Even an invalid saved lock is not opened before refusing a zero budget.
    fs::write(&fixture.lock, b"not JSON").unwrap();
    refuses(bounded(false, 0, 100), "source limits must be positive");
    assert_eq!(fixture.lock_bytes(), b"not JSON");
    fs::write(&fixture.lock, original).unwrap();
    let summary = success(
        fixture
            .bare_command(false)
            .args([
                "--max-source-bytes",
                "536870912",
                "--max-source-entries",
                "100000",
                "--repository",
                &format!("{TASK_URL}={}", fixture.tasks.display()),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(summary["member_count"], 2);
}

#[test]
fn registry_sha1_and_sha256_casehex_revisions_reach_actual_git_lookup() {
    for format in ["sha1", "sha256"] {
        let mut fixture = Fixture::new(true);
        if format == "sha256" {
            // Replace only this test-owned registry object store; task objects
            // remain SHA-1 to exercise the two independent source identities.
            fs::remove_dir_all(fixture.registry.join(".git")).unwrap();
            git(
                &fixture.registry,
                &["init", "--quiet", "--object-format=sha256"],
            );
            fixture.registry_revision =
                commit(&fixture.registry, &["registry.json"], "SHA-256 registry");
        }
        fixture.registry_revision = fixture.registry_revision.to_ascii_uppercase();
        fixture.acquire();
        let lock = HarborDatasetLockV1::from_json_bytes(&fixture.lock_bytes()).unwrap();
        assert_eq!(
            lock.metadata().registry_git_commit(),
            fixture.registry_revision
        );
        assert_eq!(
            success(fixture.inspect().output().unwrap())["member_count"],
            2
        );
    }
}

#[test]
fn source_budgets_are_optional_and_have_no_fixed_upper_ceiling() {
    let fixture = Fixture::new(true);
    let mapping = format!("{TASK_URL}={}", fixture.tasks.display());
    let summary = success(
        fixture
            .bare_command(true)
            .args(["--repository", &mapping])
            .output()
            .unwrap(),
    );
    assert_eq!(summary["member_count"], 2);
    let original = fixture.lock_bytes();
    for (bytes, entries) in [
        (536_870_913, 100),
        (1_048_576, 100_001),
        (u64::MAX, usize::MAX),
    ] {
        let summary = success(
            fixture
                .bare_command(false)
                .args([
                    "--repository",
                    &mapping,
                    "--max-source-bytes",
                    &bytes.to_string(),
                    "--max-source-entries",
                    &entries.to_string(),
                ])
                .output()
                .unwrap(),
        );
        assert_eq!(summary["member_count"], 2);
        assert_eq!(fixture.lock_bytes(), original);
    }
}

#[test]
fn large_git_registry_and_executable_lock_reopen_through_actual_cli() {
    let mut fixture = Fixture::new(true);
    let description = "d".repeat(16 * 1024 * 1024 + 1);
    let registry = serde_json::to_vec(&json!([{
        "name": "synthetic", "version": "1.0", "description": description,
        "tasks": NAMES.iter().map(|name| json!({
            "name": name, "git_url": TASK_URL, "git_commit_id": fixture.task_revision,
            "path": format!("tasks/{name}")
        })).collect::<Vec<_>>()
    }]))
    .unwrap();
    fs::write(fixture.registry.join("registry.json"), &registry).unwrap();
    fixture.registry_revision = commit(&fixture.registry, &["registry.json"], "large registry");
    fixture.acquire();
    // JSON whitespace does not change lock identity; the real lock reader must
    // accept it without needing thousands of redundant Git subprocesses here.
    let mut original = vec![b' '; 16 * 1024 * 1024 + 1];
    original.extend_from_slice(&fixture.lock_bytes());
    fs::write(&fixture.lock, &original).unwrap();
    assert_eq!(
        success(fixture.inspect().output().unwrap())["member_count"],
        2
    );
    assert_eq!(
        success(fixture.command(false).output().unwrap())["member_count"],
        2
    );
    assert_eq!(fixture.lock_bytes(), original);
    fixture.assert_no_run_artifacts();
}

// The wrapper observes the exact production HTTPS argv and supplies real local Git objects.
// It does not claim to test TLS or an external host, and never substitutes task/report bytes.
fn observe_fetch(fixture: &Fixture, command: &mut Command, mode: &str) -> PathBuf {
    let bin = fixture.root.path().join("fetch-bin");
    fs::create_dir_all(&bin).unwrap();
    let log = fixture.root.path().join("fetch.jsonl");
    fs::write(bin.join("git"), r#"#!/usr/bin/python3 -I
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
import json, os, subprocess, sys, tempfile
args = sys.argv[1:]
mode = os.environ['AIPERF_TEST_FETCH_MODE']
input_bytes = sys.stdin.buffer.read() if 'fetch' in args else b''
auth_checked = False
if 'fetch' in args and mode == 'auth-success':
    request = ('url=' + os.environ['AIPERF_TEST_FETCH_URL'] + '\n\n').encode()
    checked = subprocess.run([os.environ['AIPERF_TEST_REAL_GIT'], '-C', args[1], 'credential', 'fill'], input=request, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert checked.returncode == 0
    fields = dict(line.split(b'=', 1) for line in checked.stdout.splitlines() if b'=' in line)
    assert fields[b'username'] == b'fixture-user' and fields[b'password'] == b'fixture-pass'
    assert all('fixture-user' not in arg and 'fixture-pass' not in arg for arg in args)
    auth_checked = True
if 'init' in args or 'fetch' in args:
    safe = {'GIT_CONFIG_GLOBAL', 'GIT_CONFIG_NOSYSTEM', 'GIT_CONFIG_COUNT', 'GIT_NO_REPLACE_OBJECTS', 'GIT_NO_LAZY_FETCH'}
    with open(os.environ['AIPERF_TEST_FETCH_LOG'], 'a') as log:
        log.write(json.dumps({'argv': args, 'stdin': input_bytes.decode(), 'auth_checked': auth_checked, 'git_env': {k: v for k, v in os.environ.items() if k in safe}}) + '\n')
if 'init' in args and mode == 'init-failure':
    sys.exit(97)
if 'fetch' in args:
    assert args[-2] == '--'
    assert args[-1] == os.environ['AIPERF_TEST_FETCH_URL']
    assert '--stdin' in args and '--filter=blob:none' in args
    refs = input_bytes.decode().splitlines()
    assert refs and all(len(ref) == 40 and all(c in '0123456789abcdef' for c in ref) for ref in refs)
    if '--depth=1' in args:
        assert refs == [os.environ['AIPERF_TEST_FETCH_REVISION']]
    if mode == 'fetch-failure':
        sys.stderr.write('private-fetch-credential-do-not-print\n')
        sys.exit(98)
    args[-1] = 'file://' + os.environ['AIPERF_TEST_FETCH_REPOSITORY']
    args = ['-c', 'protocol.file.allow=always'] + args
    input_file = tempfile.TemporaryFile()
    input_file.write(input_bytes)
    input_file.seek(0)
    os.dup2(input_file.fileno(), 0)
os.execv(os.environ['AIPERF_TEST_REAL_GIT'], ['git'] + args)
"#).unwrap();
    fs::set_permissions(bin.join("git"), fs::Permissions::from_mode(0o700)).unwrap();
    let path = std::env::var_os("PATH").unwrap();
    let real_git = std::env::split_paths(&path)
        .map(|dir| dir.join("git"))
        .find(|git| git.is_file())
        .unwrap();
    git(
        &fixture.tasks,
        &["config", "uploadpack.allowFilter", "true"],
    );
    git(
        &fixture.tasks,
        &["config", "uploadpack.allowAnySHA1InWant", "true"],
    );
    command
        .arg("--cache-dir")
        .arg(fixture.root.path().join("eval-cache"));
    command
        .env(
            "PATH",
            std::env::join_paths(std::iter::once(bin).chain(std::env::split_paths(&path))).unwrap(),
        )
        .env("AIPERF_TEST_REAL_GIT", real_git)
        .env("AIPERF_TEST_FETCH_URL", TASK_URL)
        .env("AIPERF_TEST_FETCH_REVISION", &fixture.task_revision)
        .env("AIPERF_TEST_FETCH_REPOSITORY", &fixture.tasks)
        .env("AIPERF_TEST_FETCH_LOG", &log)
        .env("AIPERF_TEST_FETCH_MODE", mode)
        .env("GIT_OBJECT_DIRECTORY", "/nonexistent/private-sentinel");
    log
}

#[test]
fn initial_registry_auth_reaches_real_git_helper_without_entering_root_lock_or_logs() {
    for mode in ["inline", "username-only", "operator-helper"] {
        let mut fixture = Fixture::new(true);
        let root_task = fixture.tasks.join("tasks/zeta");
        for name in [
            "task.toml",
            "instruction.md",
            "environment",
            "tests",
            "private.txt",
        ] {
            fs::rename(root_task.join(name), fixture.tasks.join(name)).unwrap();
        }
        fixture.task_revision = commit(&fixture.tasks, &["."], "unnamed repository root");
        let authored = match mode {
            "inline" => TASK_URL.replacen("https://", "https://fixture-user:fixture-p%61ss@", 1),
            "username-only" => TASK_URL.replacen("https://", "https://fixture-user@", 1),
            _ => TASK_URL.to_owned(),
        };
        let mut registry: Value =
            serde_json::from_slice(&fs::read(fixture.registry.join("registry.json")).unwrap())
                .unwrap();
        for member in registry[0]["tasks"].as_array_mut().unwrap() {
            member["git_url"] = json!(authored);
            member["git_commit_id"] = json!(fixture.task_revision);
        }
        registry[0]["tasks"][0]["path"] = json!(".");
        fs::write(
            fixture.registry.join("registry.json"),
            serde_json::to_vec(&registry).unwrap(),
        )
        .unwrap();
        fixture.registry_revision = commit(
            &fixture.registry,
            &["registry.json"],
            "private source authority",
        );
        let operator = fixture.root.path().join("operator.gitconfig");
        fs::write(&operator, "[credential]\n helper = \"!f() { printf 'username=fixture-user\\npassword=fixture-pass\\n'; }; f\"\n").unwrap();
        let mut command = fixture.unmapped_command(true);
        command
            .arg("--fetch")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_COUNT", "0");
        if mode == "inline" {
            command.env("GIT_CONFIG_GLOBAL", "/dev/null");
        } else {
            command.env("GIT_CONFIG_GLOBAL", &operator);
        }
        let log = observe_fetch(&fixture, &mut command, "auth-success");
        let output = command.output().unwrap();
        let stdout = output.stdout.clone();
        let stderr = output.stderr.clone();
        let summary = success(output);
        assert_eq!(summary["member_count"], 2);
        let lock_bytes = fixture.lock_bytes();
        let lock = HarborDatasetLockV1::from_json_bytes(&lock_bytes).unwrap();
        assert_eq!(lock.metadata().members()[0].git_url(), TASK_URL);
        let value: Value = serde_json::from_slice(&lock_bytes).unwrap();
        assert_eq!(
            value["metadata"]["members"][0]
                .get("root_default_task_name")
                .is_some(),
            mode != "operator-helper"
        );
        let log_bytes = fs::read(&log).unwrap();
        let rows = String::from_utf8(log_bytes.clone())
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(
            rows.iter()
                .filter(|row| row["auth_checked"] == true)
                .count(),
            2
        );
        for bytes in [&lock_bytes, &stdout, &stderr, &log_bytes] {
            let text = String::from_utf8_lossy(bytes);
            for secret in ["fixture-user", "fixture-pass", "fixture-p%61ss"] {
                assert!(
                    !text.contains(secret),
                    "credentials leaked to public output"
                );
            }
        }
        let mut reopen = fixture.unmapped_command(false);
        reopen
            .args(["--fetch", "--offline"])
            .env("GIT_CONFIG_GLOBAL", "/dev/null");
        observe_fetch(&fixture, &mut reopen, "fetch-failure");
        let reopened = success(reopen.output().unwrap());
        assert_eq!(reopened["source_cache"][0]["fetch_commands"], 0);
        assert_eq!(fixture.lock_bytes(), lock_bytes);
    }
}

#[test]
fn explicit_fetch_uses_exact_commits_private_repositories_and_reuses_offline_membership() {
    let fixture = Fixture::new(true);
    let mut command = fixture.unmapped_command(true);
    command.arg("--fetch");
    let log = observe_fetch(&fixture, &mut command, "success");
    // An explicit root must not need a default-cache environment.
    command
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .env_remove("AIPERF_CACHE_DIR");
    let first = success(command.output().unwrap());
    let lock = fixture.lock_bytes();
    let rows = fs::read_to_string(&log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        rows.len(),
        3,
        "one private init, one blobless commit fetch and one member-blob batch"
    );
    let init_args = rows[0]["argv"].as_array().unwrap();
    let init_index = init_args.iter().position(|v| v == "init").unwrap();
    assert_eq!(
        init_args[init_index..],
        [
            json!("init"),
            json!("--bare"),
            json!("--quiet"),
            json!("--template="),
            json!("--object-format=sha1"),
            json!(".")
        ]
    );
    let repository = rows[0]["argv"][1].as_str().unwrap();
    assert!(
        !Path::new(repository).exists(),
        "private fetched repository must be dropped after invocation"
    );
    let fetch_args = rows[1]["argv"].as_array().unwrap();
    assert_eq!(&fetch_args[..2], &[json!("-C"), json!(repository)]);
    for config in [
        "protocol.allow=never",
        "protocol.https.allow=always",
        "core.hooksPath=/dev/null",
        "fetch.fsckObjects=true",
        "transfer.fsckObjects=true",
    ] {
        assert!(
            fetch_args
                .windows(2)
                .any(|pair| pair == [json!("-c"), json!(config)])
        );
    }
    let fetch_index = fetch_args.iter().position(|v| v == "fetch").unwrap();
    assert_eq!(
        &fetch_args[fetch_index..],
        &[
            json!("fetch"),
            json!("--no-tags"),
            json!("--no-auto-maintenance"),
            json!("--no-write-fetch-head"),
            json!("--stdin"),
            json!("--depth=1"),
            json!("--refetch"),
            json!("--filter=blob:none"),
            json!("--"),
            json!(TASK_URL)
        ]
    );
    assert_eq!(rows[1]["stdin"], format!("{}\n", fixture.task_revision));
    let blob_refs = rows[2]["stdin"]
        .as_str()
        .unwrap()
        .lines()
        .collect::<Vec<_>>();
    assert!(!blob_refs.is_empty());
    for id in blob_refs {
        assert_eq!(git(&fixture.tasks, &["cat-file", "-t", id]), "blob");
    }
    assert_eq!(first["source_cache"][0]["fetch_commands"], 2);
    assert!(
        first["source_cache"][0]["received_object_bytes"]
            .as_u64()
            .unwrap()
            > 0
    );
    assert_eq!(first["source_cache"][0]["full_tree"], false);
    assert!(rows[1]["git_env"].get("GIT_OBJECT_DIRECTORY").is_none());
    assert_eq!(rows[1]["git_env"]["GIT_CONFIG_GLOBAL"], "/dev/null");
    assert_eq!(rows[1]["git_env"]["GIT_NO_REPLACE_OBJECTS"], "1");
    assert_eq!(rows[1]["git_env"]["GIT_NO_LAZY_FETCH"], "1");
    fs::rename(
        &fixture.registry,
        fixture.root.path().join("registry-unavailable"),
    )
    .unwrap();
    let mut reuse = fixture.unmapped_command(false);
    reuse.args(["--fetch", "--offline"]);
    observe_fetch(&fixture, &mut reuse, "fetch-failure");
    reuse
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .env_remove("AIPERF_CACHE_DIR");
    let mut reacquired = success(reuse.output().unwrap());
    assert_eq!(
        reacquired
            .as_object_mut()
            .unwrap()
            .remove("verified_members"),
        Some(json!(2))
    );
    assert_eq!(reacquired["source_cache"][0]["fetch_commands"], 0);
    assert_eq!(reacquired["source_cache"][0]["received_object_bytes"], 0);
    assert_eq!(
        reacquired["source_cache"][0]["url_sha256"],
        first["source_cache"][0]["url_sha256"]
    );
    reacquired.as_object_mut().unwrap().remove("source_cache");
    let mut first = first;
    first.as_object_mut().unwrap().remove("source_cache");
    assert_eq!(reacquired, first);
    let rows = fs::read_to_string(&log).unwrap();
    assert_eq!(
        rows.lines().count(),
        4,
        "warm hit initializes a private snapshot but never calls fetch"
    );
    assert_eq!(fixture.lock_bytes(), lock);
}

#[test]
fn fully_mapped_acquisition_needs_no_default_cache_environment() {
    let fixture = Fixture::new(true);
    let mut create = fixture.command(true);
    create
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .env_remove("AIPERF_CACHE_DIR");
    success(create.output().unwrap());
    let mut reuse = fixture.command(false);
    reuse
        .env_remove("HOME")
        .env_remove("XDG_CACHE_HOME")
        .env_remove("AIPERF_CACHE_DIR");
    let summary = success(reuse.output().unwrap());
    assert_eq!(summary["verified_members"], 2);
    assert_eq!(summary["source_cache"], json!([]));
}

#[test]
fn fetch_opt_in_and_fetch_failures_publish_no_lock_or_task_success() {
    for (mode, message) in [
        ("missing-opt-in", "every locked URL requires"),
        (
            "init-failure",
            "unable to initialize source object repository",
        ),
        ("fetch-failure", "exact locked source fetch failed"),
    ] {
        let fixture = Fixture::new(true);
        let mut command = fixture.unmapped_command(true);
        if mode != "missing-opt-in" {
            command.arg("--fetch");
        }
        let log = observe_fetch(&fixture, &mut command, mode);
        let output = command.output().unwrap();
        assert!(!String::from_utf8_lossy(&output.stderr).contains("private-fetch-credential"));
        refuses(output, message);
        assert!(!fixture.lock.exists());
        if mode == "missing-opt-in" {
            assert!(
                !log.exists(),
                "missing opt-in must not initialize/fetch repositories"
            );
        } else {
            let rows = fs::read_to_string(&log).unwrap();
            let init: Value = serde_json::from_str(rows.lines().next().unwrap()).unwrap();
            assert_eq!(init["argv"][0], "-C");
            assert!(Path::new(init["argv"][1].as_str().unwrap()).is_absolute());
            assert!(!Path::new(init["argv"][1].as_str().unwrap()).exists());
        }
        assert!(!fixture.root.path().join("trials").exists());
        assert!(!fixture.root.path().join("report.json").exists());
    }
}

#[test]
fn five_hundred_real_git_tasks_lock_normalize_and_sample_through_cli() {
    let mut fixture = Fixture::new(true);
    let files = [
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "tests/test.sh",
        "private.txt",
    ];
    let mut members = Vec::new();
    for ordinal in 0..500 {
        let name = format!("member-{ordinal:04}");
        let directory = fixture.tasks.join("tasks").join(&name);
        fs::create_dir_all(directory.join("environment")).unwrap();
        fs::create_dir_all(directory.join("tests")).unwrap();
        for file in files {
            fs::copy(
                fixture.tasks.join("tasks/zeta").join(file),
                directory.join(file),
            )
            .unwrap();
        }
        members.push(json!({"name": name, "git_url": TASK_URL, "git_commit_id": "pending", "path": format!("tasks/{name}")}));
    }
    fixture.task_revision = commit(&fixture.tasks, &["tasks"], "500 synthetic tasks");
    for member in &mut members {
        member["git_commit_id"] = json!(fixture.task_revision);
    }
    fs::write(
        fixture.registry.join("registry.json"),
        serde_json::to_vec(&json!([{
            "name": "synthetic", "version": "1.0",
            "description": "500-member CLI fixture only", "tasks": members
        }]))
        .unwrap(),
    )
    .unwrap();
    fixture.registry_revision =
        commit(&fixture.registry, &["registry.json"], "500 ordered members");
    let summary = success(
        fixture
            .bare_command(true)
            .args([
                "--max-source-bytes",
                "536870912",
                "--max-source-entries",
                "100000",
                "--repository",
                &format!("{TASK_URL}={}", fixture.tasks.display()),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(summary["member_count"], 500);
    let lock = HarborDatasetLockV1::from_json_bytes(&fixture.lock_bytes()).unwrap();
    assert_eq!(lock.members().len(), 500);
    for (ordinal, member) in lock.members().iter().enumerate() {
        assert_eq!(member.ordinal, ordinal as u32);
        assert_eq!(member.name, format!("member-{ordinal:04}"));
        assert_eq!(
            lock.metadata().members()[ordinal].git_commit_id(),
            fixture.task_revision
        );
    }
    let preview = success(fixture.inspect().args(["--sample", "7"]).output().unwrap());
    let selected = preview["selection"]["ordinals"].as_array().unwrap();
    assert_eq!(selected.len(), 7);
    assert!(
        selected
            .windows(2)
            .all(|pair| pair[0].as_u64() < pair[1].as_u64())
    );
    fixture.assert_no_run_artifacts();
}

#[test]
fn zero_budgets_and_mutable_registry_ref_refuse_before_git() {
    let root = tempfile::tempdir().unwrap();
    let lock = root.path().join("lock.json");
    let lock_command = |revision: &str| {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["eval", "dataset", "lock", "-o"])
            .arg(&lock)
            .args(["--harbor-dataset", "synthetic@1.0", "--registry-repository"])
            .arg(root.path().join("missing-git"))
            .args(["--registry-url", REGISTRY_URL])
            .arg(format!("--registry-revision={revision}"));
        command
    };
    let valid_revision = "a".repeat(40);
    for (args, expected) in [
        (
            vec!["--max-source-bytes", "0", "--max-source-entries", "1"],
            "must be positive",
        ),
        (
            vec!["--max-source-bytes", "1", "--max-source-entries", "0"],
            "must be positive",
        ),
    ] {
        refuses(
            lock_command(&valid_revision).args(args).output().unwrap(),
            expected,
        );
        assert!(!lock.exists());
    }
    for revision in ["HEAD", "main", "v1.0", "-bad-option"] {
        refuses(
            lock_command(revision)
                .args([
                    "--max-source-bytes",
                    "1048576",
                    "--max-source-entries",
                    "100",
                ])
                .output()
                .unwrap(),
            "full 40- or 64-hex Git commit ID",
        );
        assert!(!lock.exists());
    }
}

/// Reacquisition never resolves a registry: `acquire` takes no registry or
/// release input at all, and `lock` never replaces an existing lock. Its
/// repository mappings must be exact and complete.
#[test]
fn reacquisition_never_resolves_a_registry_and_refuses_mapping_ambiguity() {
    let fixture = Fixture::new(true);
    fixture.acquire();
    let bytes = fixture.lock_bytes();
    for args in [
        vec!["--harbor-dataset", "synthetic"],
        vec!["--registry-url", REGISTRY_URL],
        vec!["--registry-revision", fixture.registry_revision.as_str()],
        vec!["--registry-repository", fixture.registry.to_str().unwrap()],
    ] {
        refuses(
            fixture.command(false).args(args).output().unwrap(),
            "unexpected argument",
        );
    }
    refuses(
        fixture.command(true).output().unwrap(),
        "a lock is never replaced",
    );
    for mapping in [
        format!("{TASK_URL}={}", fixture.tasks.display()),
        format!(
            "https://example.invalid/extra.git={}",
            fixture.tasks.display()
        ),
    ] {
        let message = if mapping.starts_with(TASK_URL) {
            "duplicate"
        } else {
            "exact locked URL"
        };
        refuses(
            fixture
                .command(false)
                .args(["--repository", &mapping])
                .output()
                .unwrap(),
            message,
        );
    }
    refuses(
        fixture.unmapped_command(false).output().unwrap(),
        "every locked URL requires",
    );
    assert_eq!(fixture.lock_bytes(), bytes);
}

/// A metadata-only lock records no content digests, so `acquire` without
/// `--output` cannot do anything whatever the source mappings are. The
/// refusal must say that, not send the operator to `--repository`/`--fetch`
/// (which would only trigger a source-acquisition attempt and then fail for
/// the real reason).
#[test]
fn acquire_names_the_metadata_only_reason_before_asking_for_source_mappings() {
    let fixture = Fixture::new(true);
    let metadata = fixture.metadata_lock();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .current_dir(fixture.root.path())
        .args(["eval", "dataset", "acquire", "--lock"])
        .arg(&metadata);
    let output = command.output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    refuses(
        output,
        "a metadata-only lock records no content digests to re-verify",
    );
    assert!(
        !stderr.contains("every locked URL requires"),
        "the source-mapping refusal misdirects a metadata-only lock: {stderr}"
    );
    for remedy in ["--output DIR", "--repository URL=PATH", "--fetch"] {
        assert!(stderr.contains(remedy), "missing remedy {remedy}: {stderr}");
    }
}

/// `inspect --artifact` must name the artifact it could not open: an
/// operator holding several staged trees cannot act on the bare OS error,
/// and an unreadable parent and an unreadable artifact read identically.
#[test]
fn inspect_names_the_artifact_path_when_it_cannot_be_opened() {
    let fixture = Fixture::new(true);
    fixture.acquire();
    for missing in [
        fixture.root.path().join("staged-artifact-missing"),
        fixture.root.path().join("no-such-dir/staged"),
    ] {
        let output = fixture
            .inspect()
            .args(["--artifact"])
            .arg(&missing)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        refuses(output, "unable to open source artifact");
        assert!(
            stderr.contains(&missing.display().to_string()),
            "the refusal must name the artifact path: {stderr}"
        );
        let cause = std::io::Error::from_raw_os_error(libc::ENOENT).to_string();
        assert!(
            stderr.contains(&cause),
            "the OS cause must survive: {stderr}"
        );
    }
}

fn reseal_members(document: &mut Value) {
    let members: Vec<HarborDatasetMemberV1> =
        serde_json::from_value(document["members"].clone()).unwrap();
    let bytes = serde_json::to_vec(&members).unwrap();
    let mut hash = Sha256::new();
    hash.update(b"aiperf:harbor-dataset-lock-v1\0");
    hash.update(
        document["metadata"]["digest_sha256"]
            .as_str()
            .unwrap()
            .as_bytes(),
    );
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
    document["digest_sha256"] = json!(format!("{:x}", hash.finalize()));
}

#[test]
fn strict_lock_and_resealed_content_tampering_refuse_reacquisition() {
    let fixture = Fixture::new(true);
    fixture.acquire();
    let original: Value = serde_json::from_slice(&fixture.lock_bytes()).unwrap();
    for (pointer, value, expected, reseal) in [
        (
            "/digest_sha256",
            json!("0".repeat(64)),
            "digest mismatch",
            false,
        ),
        (
            "/members/1/ordinal",
            json!(0),
            "ordinal/name mismatch",
            false,
        ),
        (
            "/schema",
            json!("harbor-dataset-lock-v999"),
            "unknown dataset lock schema",
            false,
        ),
        (
            "/schema",
            json!("harbor-dataset-lock-v2"),
            "strict JSON",
            false,
        ),
        (
            "/members/1/harbor_sha256",
            json!("0".repeat(64)),
            "source/package digest mismatch",
            true,
        ),
        (
            "/members/1/source_digest",
            json!(ArtifactDigest::from_bytes(b"wrong source")),
            "source/package digest mismatch",
            true,
        ),
        (
            "/members/1/normalized_package_digest",
            json!(ArtifactDigest::from_bytes(b"wrong package")),
            "source/package digest mismatch",
            true,
        ),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = value;
        if reseal {
            reseal_members(&mut changed);
        }
        let bytes = serde_json::to_vec(&changed).unwrap();
        fs::write(&fixture.lock, &bytes).unwrap();
        refuses(fixture.command(false).output().unwrap(), expected);
        assert_eq!(
            fixture.lock_bytes(),
            bytes,
            "refusal must not repair/overwrite an invalid lock"
        );
    }
    for pointer in ["", "/members/0", "/metadata"] {
        let mut changed = original.clone();
        changed
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unexpected".to_owned(), json!(true));
        fs::write(&fixture.lock, serde_json::to_vec(&changed).unwrap()).unwrap();
        refuses(
            fixture.command(false).output().unwrap(),
            "executable lock JSON",
        );
    }
}

#[test]
fn symlink_lock_names_never_grant_creation_or_reuse_authority() {
    let fixture = Fixture::new(true);
    let target = fixture.root.path().join("absent-target.json");
    symlink(&target, &fixture.lock).unwrap();
    let output = fixture.command(true).output().unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert!(!target.exists());
    assert!(
        fs::symlink_metadata(&fixture.lock)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    fs::write(&target, b"private-sentinel").unwrap();
    assert!(!fixture.command(true).output().unwrap().status.success());
    assert_eq!(fs::read(&target).unwrap(), b"private-sentinel");
}

#[test]
fn registry_and_task_reads_ignore_ambient_git_object_and_config_overrides() {
    let fixture = Fixture::new(true);
    let output = fixture
        .command(true)
        .env("GIT_DIR", "/nonexistent/private-sentinel")
        .env("GIT_WORK_TREE", "/nonexistent/private-sentinel")
        .env("GIT_OBJECT_DIRECTORY", "/nonexistent/private-sentinel")
        .env("GIT_CONFIG_COUNT", "1")
        .env("GIT_CONFIG_KEY_0", "core.attributesFile")
        .env("GIT_CONFIG_VALUE_0", "/nonexistent/private-sentinel")
        .output()
        .unwrap();
    let summary = success(output);
    assert_eq!(summary["member_count"], 2);
    fixture.assert_no_run_artifacts();
}
