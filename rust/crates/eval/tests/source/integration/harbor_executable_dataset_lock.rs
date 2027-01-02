// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Executable dataset lock admission over real pinned standard-task Git trees.
//!
//! These tests acquire and normalize packages; they do not provision containers or run agents.

#![cfg(unix)]

use aiperf_eval::source::import::{
    acquire_dataset_lock, reacquire_dataset_lock, resolve_metadata_lock,
};
use std::{
    cell::RefCell, collections::HashMap, fs, os::unix::fs::PermissionsExt, path::Path,
    process::Command,
};

use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::model::wire::import::{
    HarborDatasetLockV1, HarborDatasetMemberV1, HarborDatasetMetadataLockV1,
    HarborDatasetSourceLimits, HarborImportError,
};
use aiperf_eval::source::import::{
    AcquiredSource, HarborImporter, HarborSource, ImportedTask, NativeSourceAcquirer,
    SourceAcquirer,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const TASK_URL: &str = "https://example.org/harbor/tasks.git";
const REGISTRY_URL: &str = "https://example.org/harbor/registry.git";
const REGISTRY_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const MANIFEST: &str = "schema_version = '1.0'\n[agent]\ntimeout_sec = 30\n[verifier]\ntimeout_sec = 30\n[environment]\ncpus = 1\nmemory_mb = 512\nallow_internet = false\n";

fn git(repository: &Path, arguments: &[&str]) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository)
        .args(arguments)
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .output()
        .expect("run fixture Git command");
    assert!(
        output.status.success(),
        "Git {arguments:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .expect("Git stdout is UTF-8")
        .trim()
        .to_owned()
}

fn commit(repository: &Path) -> String {
    git(repository, &["add", "tasks"]);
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
            "synthetic standard Harbor tasks",
        ],
    );
    git(repository, &["rev-parse", "HEAD"])
}

struct Fixture {
    root: tempfile::TempDir,
    revision: String,
    names: Vec<String>,
}

impl Fixture {
    fn new(names: Vec<String>) -> Self {
        let root = tempfile::tempdir().expect("fixture repository");
        git(root.path(), &["init", "--quiet", "--object-format=sha1"]);
        git(root.path(), &["config", "user.name", "Harbor Fixture"]);
        git(
            root.path(),
            &["config", "user.email", "fixture@example.invalid"],
        );
        git(root.path(), &["config", "core.autocrlf", "false"]);
        git(root.path(), &["config", "core.fileMode", "true"]);
        git(root.path(), &["config", "core.attributesFile", "/dev/null"]);
        for name in &names {
            let task = root.path().join("tasks").join(name);
            fs::create_dir_all(task.join("environment")).expect("environment directory");
            fs::create_dir_all(task.join("tests")).expect("verifier directory");
            fs::write(task.join("task.toml"), MANIFEST).expect("standard manifest");
            fs::write(
                task.join("instruction.md"),
                format!("Solve synthetic task {name}.\n"),
            )
            .expect("instruction");
            fs::write(task.join("environment/Dockerfile"), "FROM alpine:3.20\n")
                .expect("Dockerfile");
            fs::write(
                task.join("tests/test.sh"),
                "#!/bin/sh\nprintf '1\\n' > /logs/verifier/reward.txt\n",
            )
            .expect("verifier script");
            fs::set_permissions(
                task.join("tests/test.sh"),
                fs::Permissions::from_mode(0o755),
            )
            .expect("executable verifier");
            fs::write(
                task.join("README.md"),
                "Synthetic lock fixture, not a benchmark result.\n",
            )
            .expect("non-executable metadata");
        }
        let revision = commit(root.path());
        Self {
            root,
            revision,
            names,
        }
    }

    fn two() -> Self {
        // Deliberately not lexical order: registry order must survive acquisition and selection.
        Self::new(vec!["zeta".to_owned(), "alpha".to_owned()])
    }

    fn mappings(&self) -> HashMap<String, String> {
        HashMap::from([(
            TASK_URL.to_owned(),
            self.root
                .path()
                .to_str()
                .expect("repository UTF-8")
                .to_owned(),
        )])
    }

    fn metadata(&self) -> HarborDatasetMetadataLockV1 {
        self.metadata_at(&self.revision)
    }

    fn metadata_at(&self, revision: &str) -> HarborDatasetMetadataLockV1 {
        let members = self
            .names
            .iter()
            .map(|name| {
                json!({
                    "name": name,
                    "git_url": TASK_URL,
                    "git_commit_id": revision,
                    "path": format!("tasks/{name}")
                })
            })
            .collect::<Vec<_>>();
        let registry = serde_json::to_vec(&json!([{
            "name": "synthetic", "version": "1.0", "description": "standard task lock fixture",
            "tasks": members
        }]))
        .expect("registry JSON");
        resolve_metadata_lock(&registry, REGISTRY_URL, REGISTRY_COMMIT, "synthetic", "1.0")
            .expect("pinned metadata lock")
    }

    fn source(&self, name: &str) -> HarborSource {
        HarborSource::pinned_git(
            self.root.path().to_str().expect("repository UTF-8"),
            &self.revision,
            format!("tasks/{name}/task.toml"),
        )
        .expect("pinned task source")
    }

    fn acquire(&self, acquirer: &dyn SourceAcquirer) -> (HarborDatasetLockV1, Vec<ImportedTask>) {
        acquire_dataset_lock(self.metadata(), &self.mappings(), acquirer, limits())
            .expect("all standard tasks normalize into executable packages")
    }
}

fn limits() -> HarborDatasetSourceLimits {
    HarborDatasetSourceLimits {
        bytes: 16 * 1024 * 1024,
        entries: 10_000,
    }
}

#[derive(Default)]
struct RecordingAcquirer {
    paths: RefCell<Vec<String>>,
    replacement: Option<(String, AcquiredSource)>,
    refuse_path: Option<String>,
}

impl SourceAcquirer for RecordingAcquirer {
    fn acquire(&self, source: &HarborSource) -> Result<Vec<u8>, HarborImportError> {
        self.acquire_artifact(source)
            .map(|artifact| artifact.primary_bytes().to_vec())
    }

    fn acquire_artifact(&self, source: &HarborSource) -> Result<AcquiredSource, HarborImportError> {
        let HarborSource::PinnedGit { package_path, .. } = source else {
            panic!("dataset must acquire exact pinned Git members")
        };
        self.paths.borrow_mut().push(package_path.clone());
        if self.refuse_path.as_ref() == Some(package_path) {
            return Err(HarborImportError::Unavailable(
                "injected missing locked member".to_owned(),
            ));
        }
        if let Some((path, artifact)) = &self.replacement
            && path == package_path
        {
            return Ok(artifact.clone());
        }
        NativeSourceAcquirer.acquire_artifact(source)
    }
}

fn assert_invalid(error: HarborImportError, expected: &str) {
    assert!(
        matches!(&error, HarborImportError::InvalidPackage(reason) if reason.contains(expected)),
        "expected {expected:?}, got {error}"
    );
}

#[test]
fn dataset_owner_requires_complete_task_manifest_trees_from_every_acquirer() {
    let fixture = Fixture::two();
    let acquirer = RecordingAcquirer {
        replacement: Some((
            "tasks/zeta/task.toml".to_owned(),
            AcquiredSource::file(MANIFEST.as_bytes().to_vec()),
        )),
        ..Default::default()
    };
    assert_invalid(
        acquire_dataset_lock(fixture.metadata(), &fixture.mappings(), &acquirer, limits())
            .unwrap_err(),
        "registry member must acquire a task.toml tree",
    );
    assert_eq!(*acquirer.paths.borrow(), ["tasks/zeta/task.toml"]);
}

#[test]
fn two_executable_members_acquire_reopen_and_reacquire_exact_commits_after_head_moves() {
    let fixture = Fixture::two();
    let acquirer = RecordingAcquirer::default();
    let (lock, tasks) = fixture.acquire(&acquirer);
    assert_eq!(
        *acquirer.paths.borrow(),
        ["tasks/zeta/task.toml", "tasks/alpha/task.toml"]
    );
    assert_eq!(lock.metadata(), &fixture.metadata());
    assert_eq!(lock.members().len(), 2);
    for (ordinal, (member, imported)) in lock.members().iter().zip(&tasks).enumerate() {
        assert_eq!(member.ordinal, ordinal as u32);
        assert_eq!(member.name, fixture.names[ordinal]);
        assert_eq!(imported.task.id.as_str(), member.name);
        assert!(imported.package.is_standard_directory());
        assert!(imported.package.live_execution_plan().is_ok());
        assert_eq!(imported.package.source_bytes(), MANIFEST.as_bytes());
        let resources = imported.package.container_resources().expect("resources");
        assert_eq!(
            resources
                .cpus()
                .and_then(aiperf_core::host_probe::cpu::CpuLimit::whole_cpus),
            Some(1)
        );
        assert_eq!(resources.memory_mb(), Some(512));
        assert_eq!(
            imported.package.verifier_command(),
            ["/bin/sh", "tests/test.sh"]
        );
        assert_eq!(member.source_digest, imported.report.source_digest);
        assert_eq!(
            member.normalized_package_digest,
            imported.report.normalized_digest
        );
        assert_eq!(member.normalized_package_digest, imported.task.digest);
        assert_eq!(member.harbor_sha256.len(), 64);
    }
    assert_ne!(
        lock.members()[0].source_digest,
        lock.members()[1].source_digest
    );
    assert_ne!(
        lock.members()[0].normalized_package_digest,
        lock.members()[1].normalized_package_digest
    );
    let bytes = lock.to_json_bytes().expect("executable lock bytes");
    let reopened = HarborDatasetLockV1::from_json_bytes(&bytes).expect("offline reopening");
    assert_eq!(reopened, lock);
    assert_eq!(reopened.to_json_bytes().unwrap(), bytes);

    fs::write(
        fixture.root.path().join("tasks/zeta/instruction.md"),
        "Changed HEAD.\n",
    )
    .expect("move task contents");
    assert_ne!(commit(fixture.root.path()), fixture.revision);
    let reacquired = reacquire_dataset_lock(
        &reopened,
        &fixture.mappings(),
        &NativeSourceAcquirer,
        limits(),
    )
    .expect("reacquire original commit, not HEAD");
    assert_eq!(reacquired, tasks);
    assert_eq!(fixture.acquire(&NativeSourceAcquirer).0, lock);
}

#[test]
fn offline_reopen_refuses_digest_ordinal_schema_and_unknown_field_mismatches() {
    let fixture = Fixture::two();
    let (lock, _) = fixture.acquire(&NativeSourceAcquirer);
    let original: Value = serde_json::from_slice(&lock.to_json_bytes().unwrap()).unwrap();
    for (pointer, replacement, reason) in [
        ("/digest_sha256", json!("0".repeat(64)), "digest mismatch"),
        ("/members/1/ordinal", json!(0), "ordinal/name mismatch"),
        (
            "/members/1/name",
            json!("unlocked-name"),
            "ordinal/name mismatch",
        ),
        (
            "/schema",
            json!("harbor-dataset-lock-v2"),
            "schema/membership",
        ),
        (
            "/members/0/harbor_sha256",
            json!("not-a-sha256"),
            "Harbor SHA-256",
        ),
    ] {
        let mut changed = original.clone();
        *changed.pointer_mut(pointer).unwrap() = replacement;
        assert_invalid(
            HarborDatasetLockV1::from_json_bytes(&serde_json::to_vec(&changed).unwrap())
                .unwrap_err(),
            reason,
        );
    }
    for pointer in ["", "/members/0"] {
        let mut changed = original.clone();
        changed
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unrecognized".to_owned(), json!(true));
        assert_invalid(
            HarborDatasetLockV1::from_json_bytes(&serde_json::to_vec(&changed).unwrap())
                .unwrap_err(),
            "executable lock JSON",
        );
    }
}

// Recompute only the public content checksum so reacquisition, not a stale JSON checksum,
// must detect each forged content identity. A lock checksum is not publisher authentication.
fn reseal_members(lock: &mut Value) {
    let members: Vec<HarborDatasetMemberV1> =
        serde_json::from_value(lock["members"].clone()).unwrap();
    let bytes = serde_json::to_vec(&members).unwrap();
    let mut hash = Sha256::new();
    hash.update(b"aiperf:harbor-dataset-lock-v1\0");
    hash.update(
        lock["metadata"]["digest_sha256"]
            .as_str()
            .unwrap()
            .as_bytes(),
    );
    hash.update((bytes.len() as u64).to_be_bytes());
    hash.update(bytes);
    lock["digest_sha256"] = json!(format!("{:x}", hash.finalize()));
}

#[test]
fn reacquisition_refuses_each_resealed_member_content_identity_mismatch() {
    let fixture = Fixture::two();
    let (lock, _) = fixture.acquire(&NativeSourceAcquirer);
    let original: Value = serde_json::from_slice(&lock.to_json_bytes().unwrap()).unwrap();
    for (field, replacement) in [
        ("harbor_sha256", json!("0".repeat(64))),
        (
            "source_digest",
            serde_json::to_value(ArtifactDigest::from_bytes(b"wrong source")).unwrap(),
        ),
        (
            "normalized_package_digest",
            serde_json::to_value(ArtifactDigest::from_bytes(b"wrong package")).unwrap(),
        ),
    ] {
        let mut changed = original.clone();
        changed["members"][1][field] = replacement;
        reseal_members(&mut changed);
        let reopened = HarborDatasetLockV1::from_json_bytes(&serde_json::to_vec(&changed).unwrap())
            .expect("structurally valid checksum is not content verification");
        assert_invalid(
            reacquire_dataset_lock(
                &reopened,
                &fixture.mappings(),
                &NativeSourceAcquirer,
                limits(),
            )
            .unwrap_err(),
            "source/package digest mismatch",
        );
    }
}

#[test]
fn raw_source_change_refuses_even_when_harbor_and_executable_content_are_unchanged() {
    let fixture = Fixture::two();
    let (lock, tasks) = fixture.acquire(&NativeSourceAcquirer);
    // This root file is neither a Harbor Packager input nor an executable projection input.
    let task_root = fixture.root.path().join("tasks/alpha");
    fs::write(
        task_root.join("notes.txt"),
        "Additional provenance bytes.\n",
    )
    .unwrap();
    let changed = NativeSourceAcquirer
        .acquire_artifact(&HarborSource::local(task_root.to_str().unwrap()).unwrap())
        .unwrap();
    let acquirer = RecordingAcquirer {
        replacement: Some(("tasks/alpha/task.toml".to_owned(), changed)),
        ..Default::default()
    };
    let (observed, imported) = fixture.acquire(&acquirer);
    assert_eq!(
        observed.members()[1].harbor_sha256,
        lock.members()[1].harbor_sha256
    );
    assert_eq!(
        imported[1].report.normalized_digest,
        tasks[1].report.normalized_digest
    );
    assert_ne!(
        observed.members()[1].source_digest,
        lock.members()[1].source_digest
    );
    assert_invalid(
        reacquire_dataset_lock(&lock, &fixture.mappings(), &acquirer, limits()).unwrap_err(),
        "source/package digest mismatch",
    );
}

#[test]
fn selecting_one_member_does_not_skip_acquisition_or_normalization_of_other_members() {
    let fixture = Fixture::two();
    let acquirer = RecordingAcquirer::default();
    let (lock, _) = fixture.acquire(&acquirer);
    assert_eq!(
        lock.select(&["zeta".to_owned()], None).unwrap().ordinals(),
        [0]
    );
    assert_eq!(acquirer.paths.borrow().len(), 2);
    let missing_second = RecordingAcquirer {
        refuse_path: Some("tasks/alpha/task.toml".to_owned()),
        ..Default::default()
    };
    assert!(reacquire_dataset_lock(&lock, &fixture.mappings(), &missing_second, limits()).is_err());
    assert_eq!(
        *missing_second.paths.borrow(),
        ["tasks/zeta/task.toml", "tasks/alpha/task.toml"]
    );

    fs::write(
        fixture.root.path().join("tasks/alpha/task.toml"),
        "[environment]\ncpus = 'invalid'\n",
    )
    .unwrap();
    let changed_revision = commit(fixture.root.path());
    let source = HarborSource::pinned_git(
        fixture.root.path().to_str().unwrap(),
        &changed_revision,
        "tasks/zeta/task.toml",
    )
    .unwrap();
    assert!(
        HarborImporter::new(&NativeSourceAcquirer)
            .import(&source)
            .is_ok()
    );
    let all_members = RecordingAcquirer::default();
    assert!(
        acquire_dataset_lock(
            fixture.metadata_at(&changed_revision),
            &fixture.mappings(),
            &all_members,
            limits(),
        )
        .is_err(),
        "a valid first task must not yield a partial executable lock"
    );
    assert_eq!(all_members.paths.borrow().len(), 2);
}

#[test]
fn aggregate_retained_byte_and_entry_budgets_include_the_unselected_member() {
    let fixture = Fixture::two();
    let usages = fixture
        .names
        .iter()
        .map(|name| {
            NativeSourceAcquirer
                .acquire_artifact(&fixture.source(name))
                .unwrap()
                .source_usage()
        })
        .collect::<Vec<_>>();
    let bytes = usages.iter().map(|usage| usage.0).sum::<u64>();
    let entries = usages.iter().map(|usage| usage.1).sum::<usize>();
    let exact = HarborDatasetSourceLimits { bytes, entries };
    let (lock, _) = acquire_dataset_lock(
        fixture.metadata(),
        &fixture.mappings(),
        &NativeSourceAcquirer,
        exact,
    )
    .expect("exact aggregate limits admit all members");
    assert_eq!(
        lock.select(&["zeta".to_owned()], None).unwrap().ordinals(),
        [0]
    );
    for bounded in [
        HarborDatasetSourceLimits {
            bytes: bytes - 1,
            entries,
        },
        HarborDatasetSourceLimits {
            bytes,
            entries: entries - 1,
        },
    ] {
        assert!(bounded.bytes >= usages[0].0 && bounded.entries >= usages[0].1);
        let acquirer = RecordingAcquirer::default();
        assert_invalid(
            acquire_dataset_lock(fixture.metadata(), &fixture.mappings(), &acquirer, bounded)
                .unwrap_err(),
            "release source budget exceeded",
        );
        assert_eq!(acquirer.paths.borrow().len(), 2);
        assert_invalid(
            reacquire_dataset_lock(&lock, &fixture.mappings(), &NativeSourceAcquirer, bounded)
                .unwrap_err(),
            "release source budget exceeded",
        );
    }
    for bounded in [
        HarborDatasetSourceLimits { bytes: 0, entries },
        HarborDatasetSourceLimits { bytes, entries: 0 },
    ] {
        let acquirer = RecordingAcquirer::default();
        assert!(
            acquire_dataset_lock(fixture.metadata(), &fixture.mappings(), &acquirer, bounded,)
                .is_err()
        );
        assert!(acquirer.paths.borrow().is_empty());
    }
}

#[test]
fn selection_is_deterministic_upstream_ordered_and_distinct_from_full_lock_identity() {
    let fixture = Fixture::new(vec![
        "zeta".to_owned(),
        "alpha".to_owned(),
        "middle".to_owned(),
    ]);
    let (lock, _) = fixture.acquire(&NativeSourceAcquirer);
    let all = lock.select(&[], None).unwrap();
    let reversed = lock
        .select(
            &["middle".to_owned(), "alpha".to_owned(), "zeta".to_owned()],
            None,
        )
        .unwrap();
    assert_eq!(all, reversed);
    assert_eq!(all.ordinals(), [0, 1, 2]);
    assert_ne!(all.digest_sha256(), lock.digest_sha256());
    let subset = lock
        .select(&["middle".to_owned(), "zeta".to_owned()], None)
        .unwrap();
    assert_eq!(subset.ordinals(), [0, 2]);
    assert_ne!(subset.digest_sha256(), all.digest_sha256());
    let sampled = lock.select(&[], Some(2)).unwrap();
    assert_eq!(sampled.ordinals().len(), 2);
    assert!(sampled.ordinals().windows(2).all(|pair| pair[0] < pair[1]));
    assert_eq!(sampled, lock.select(&fixture.names, Some(2)).unwrap());
    let reopened = HarborDatasetLockV1::from_json_bytes(&lock.to_json_bytes().unwrap()).unwrap();
    assert_eq!(sampled, reopened.select(&[], Some(2)).unwrap());
    assert_eq!(all, lock.select(&[], Some(3)).unwrap());
    assert!(
        lock.select_ordinals(&["alpha".into()], &[0], None).is_err(),
        "an existing ordinal outside the authored name filter is not selected"
    );
    assert_eq!(
        lock.select_ordinals(&["alpha".into()], &[1], None)
            .unwrap()
            .ordinals(),
        [1]
    );
    for (names, sample) in [
        (vec!["unknown".to_owned()], None),
        (Vec::new(), Some(0)),
        (Vec::new(), Some(4)),
        (vec!["zeta".to_owned()], Some(2)),
    ] {
        assert!(lock.select(&names, sample).is_err());
    }
}

#[test]
fn duplicate_names_select_distinct_sources_and_repeated_exact_members() {
    let fixture = Fixture::two();
    let rows = ["zeta", "alpha", "zeta"].map(|path| {
        json!({
            "name": "shared", "git_url": TASK_URL,
            "git_commit_id": fixture.revision, "path": format!("tasks/{path}")
        })
    });
    let registry = serde_json::to_vec(&json!([{
        "name": "synthetic", "version": "1.0", "description": "duplicate labels", "tasks": rows
    }]))
    .unwrap();
    let metadata =
        resolve_metadata_lock(&registry, REGISTRY_URL, REGISTRY_COMMIT, "synthetic", "1.0")
            .unwrap();
    let (lock, imported) = acquire_dataset_lock(
        metadata,
        &fixture.mappings(),
        &NativeSourceAcquirer,
        limits(),
    )
    .unwrap();
    assert_eq!(imported.len(), 3);
    assert_ne!(
        lock.members()[0].source_digest,
        lock.members()[1].source_digest
    );
    assert_eq!(
        lock.members()[0].source_digest,
        lock.members()[2].source_digest
    );
    assert!(lock.members().iter().all(|member| member.name == "shared"));
    let selected = lock.select(&["shared".into()], None).unwrap();
    assert_eq!(selected.ordinals(), [0, 1, 2]);
    assert_eq!(
        selected,
        lock.select(&["shared".into(), "shared".into()], None)
            .unwrap()
    );
    let reopened = HarborDatasetLockV1::from_json_bytes(&lock.to_json_bytes().unwrap()).unwrap();
    assert_eq!(selected, reopened.select(&["shared".into()], None).unwrap());
    let sampled = lock.select(&["shared".into()], Some(2)).unwrap();
    assert_eq!(sampled.ordinals().len(), 2);
    assert_eq!(
        sampled,
        reopened
            .select_ordinals(&["shared".into()], sampled.ordinals(), None)
            .unwrap()
    );
    let one = reopened
        .select_ordinals(&["shared".into()], &[1], None)
        .unwrap();
    assert_eq!(one.ordinals(), [1]);
    assert_ne!(one.digest_sha256(), selected.digest_sha256());
    for invalid in [vec![], vec![3], vec![0, 0], vec![2, 1]] {
        assert!(
            reopened
                .select_ordinals(&["shared".into()], &invalid, None)
                .is_err()
        );
    }
    assert!(
        reopened
            .select_ordinals(&["missing".into()], &[1], None)
            .is_err()
    );
    assert_eq!(lock, reopened);
}

#[test]
fn five_hundred_standard_members_acquire_and_select_without_execution() {
    let names = (0..500)
        .rev()
        .map(|index| format!("task-{index:03}"))
        .collect::<Vec<_>>();
    let fixture = Fixture::new(names);
    let acquirer = RecordingAcquirer::default();
    let (lock, tasks) = fixture.acquire(&acquirer);
    assert_eq!(acquirer.paths.borrow().len(), 500);
    assert_eq!(lock.members().len(), 500);
    assert_eq!(tasks.len(), 500);
    for (ordinal, (member, imported)) in lock.members().iter().zip(&tasks).enumerate() {
        assert_eq!(member.ordinal, ordinal as u32);
        assert_eq!(member.name, fixture.names[ordinal]);
        assert_eq!(imported.task.id.as_str(), fixture.names[ordinal]);
        assert!(imported.package.is_standard_directory());
        assert_eq!(member.normalized_package_digest, imported.task.digest);
    }
    let selected = lock
        .select(
            &[fixture.names[499].clone(), fixture.names[0].clone()],
            None,
        )
        .unwrap();
    assert_eq!(selected.ordinals(), [0, 499]);
    let sampled = lock.select(&[], Some(37)).unwrap();
    assert_eq!(sampled.ordinals().len(), 37);
    assert!(sampled.ordinals().windows(2).all(|pair| pair[0] < pair[1]));
    let reopened = HarborDatasetLockV1::from_json_bytes(&lock.to_json_bytes().unwrap()).unwrap();
    assert_eq!(sampled, reopened.select(&[], Some(37)).unwrap());
    assert_eq!(
        acquirer.paths.borrow().len(),
        500,
        "selection performs no new acquisition"
    );
}

#[test]
fn dataset_acquisition_retains_pinned_identity_and_executable_modes() {
    let fixture = Fixture::two();
    let (lock, tasks) = fixture.acquire(&NativeSourceAcquirer);
    for (name, member) in fixture.names.iter().zip(lock.members()) {
        let source = fixture.source(name);
        let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
        assert_eq!(member.source_digest, acquired.source_digest());
        let materialized = tempfile::tempdir().unwrap();
        acquired.materialize_into(materialized.path()).unwrap();
        assert_eq!(
            fs::metadata(materialized.path().join("tests/test.sh"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o755
        );
    }
    assert_eq!(
        tasks,
        reacquire_dataset_lock(&lock, &fixture.mappings(), &NativeSourceAcquirer, limits())
            .unwrap()
    );
}

#[test]
fn dataset_acquirer_preserves_export_subst_literal_and_raw_identity() {
    let mut fixture = Fixture::two();
    let task = fixture.root.path().join("tasks/alpha");
    fs::write(task.join(".gitattributes"), "README.md export-subst\n").unwrap();
    fs::write(task.join("README.md"), "$Format:%H$\n").unwrap();
    fixture.revision = commit(fixture.root.path());
    let source = fixture.source("alpha");
    // Checkout-copy acquisition retains literals regardless of export attributes.
    let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    let (lock, _) = fixture.acquire(&NativeSourceAcquirer);
    assert_eq!(lock.members()[1].source_digest, acquired.source_digest());
    let materialized = tempfile::tempdir().unwrap();
    acquired.materialize_into(materialized.path()).unwrap();
    assert_eq!(
        fs::read(materialized.path().join("README.md")).unwrap(),
        b"$Format:%H$\n"
    );
}

#[test]
fn dataset_acquirer_keeps_export_ignored_files_through_lock_reacquisition() {
    let mut fixture = Fixture::two();
    let task = fixture.root.path().join("tasks/alpha");
    fs::write(
        task.join(".gitattributes"),
        "README.md export-ignore\ntask.toml export-ignore\n",
    )
    .unwrap();
    fixture.revision = commit(fixture.root.path());
    let (lock, tasks) = fixture.acquire(&NativeSourceAcquirer);
    let acquired = NativeSourceAcquirer
        .acquire_artifact(&fixture.source("alpha"))
        .unwrap();
    assert_eq!(acquired.primary_bytes(), MANIFEST.as_bytes());
    assert_eq!(
        acquired.read("README.md").unwrap(),
        b"Synthetic lock fixture, not a benchmark result.\n"
    );
    assert_eq!(lock.members()[1].source_digest, acquired.source_digest());
    assert_eq!(
        reacquire_dataset_lock(&lock, &fixture.mappings(), &NativeSourceAcquirer, limits())
            .unwrap(),
        tasks
    );
}

#[test]
fn dataset_acquirer_materializes_contained_file_and_directory_links() {
    let mut fixture = Fixture::two();
    let task = fixture.root.path().join("tasks/alpha");
    std::os::unix::fs::symlink("README.md", task.join("alias.md")).unwrap();
    std::os::unix::fs::symlink("tests", task.join("verifier-copy")).unwrap();
    fixture.revision = commit(fixture.root.path());
    let acquired = NativeSourceAcquirer
        .acquire_artifact(&fixture.source("alpha"))
        .unwrap();
    assert_eq!(
        acquired.read("alias.md").unwrap(),
        acquired.read("README.md").unwrap()
    );
    assert_eq!(
        acquired.read("verifier-copy/test.sh").unwrap(),
        acquired.read("tests/test.sh").unwrap()
    );
    let (lock, tasks) = fixture.acquire(&NativeSourceAcquirer);
    assert_eq!(
        reacquire_dataset_lock(&lock, &fixture.mappings(), &NativeSourceAcquirer, limits())
            .unwrap(),
        tasks
    );
    let materialized = tempfile::tempdir().unwrap();
    acquired.materialize_into(materialized.path()).unwrap();
    for path in ["alias.md", "verifier-copy", "verifier-copy/test.sh"] {
        assert!(
            !fs::symlink_metadata(materialized.path().join(path))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
}

#[test]
fn dataset_acquirer_refuses_absolute_escaping_broken_and_cyclic_links() {
    for target in ["/etc/hostname", "../../outside", "missing", ".", "bad-link"] {
        let mut fixture = Fixture::two();
        std::os::unix::fs::symlink(target, fixture.root.path().join("tasks/alpha/bad-link"))
            .unwrap();
        fixture.revision = commit(fixture.root.path());
        assert!(
            NativeSourceAcquirer
                .acquire_artifact(&fixture.source("alpha"))
                .is_err()
        );
        assert!(
            acquire_dataset_lock(
                fixture.metadata(),
                &fixture.mappings(),
                &NativeSourceAcquirer,
                limits(),
            )
            .is_err()
        );
    }
}

#[test]
fn dataset_acquirer_accepts_a_task_at_the_repository_root() {
    let fixture = Fixture::two();
    let task = fixture.root.path().join("tasks/alpha");
    for name in [
        "task.toml",
        "instruction.md",
        "environment",
        "tests",
        "README.md",
    ] {
        fs::rename(task.join(name), fixture.root.path().join(name)).unwrap();
    }
    fs::remove_dir_all(fixture.root.path().join("tasks")).unwrap();
    git(fixture.root.path(), &["add", "."]);
    git(
        fixture.root.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "repository-root task",
        ],
    );
    let revision = git(fixture.root.path(), &["rev-parse", "HEAD"]);
    let registry = serde_json::to_vec(&json!([{
        "name": "root-task", "version": "1.0", "description": "repository-root task",
        "tasks": [
            {"name": "root", "git_url": TASK_URL, "git_commit_id": revision, "path": "."},
            {"name": "root-alias", "git_url": TASK_URL, "git_commit_id": revision, "path": "nested/.."}
        ]
    }]))
    .unwrap();
    let metadata =
        resolve_metadata_lock(&registry, REGISTRY_URL, REGISTRY_COMMIT, "root-task", "1.0")
            .unwrap();
    let (lock, tasks) = acquire_dataset_lock(
        metadata,
        &fixture.mappings(),
        &NativeSourceAcquirer,
        limits(),
    )
    .unwrap();
    assert_eq!(tasks.len(), 2);
    let root_name = lock.metadata().members()[0].default_task_name();
    assert_ne!(root_name, "root");
    assert_eq!(tasks[0].package.id(), root_name);
    assert_eq!(tasks[1].package.id(), root_name);
    assert_eq!(
        lock.members()[0].normalized_package_digest,
        lock.members()[1].normalized_package_digest
    );
    assert_eq!(
        reacquire_dataset_lock(&lock, &fixture.mappings(), &NativeSourceAcquirer, limits())
            .unwrap(),
        tasks
    );
    let source = HarborSource::pinned_git(
        fixture.root.path().to_str().unwrap(),
        revision,
        "./task.toml",
    )
    .unwrap();
    let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    assert_eq!(acquired.primary_bytes(), MANIFEST.as_bytes());
    assert_eq!(
        acquired.read("environment/Dockerfile").unwrap(),
        b"FROM alpine:3.20\n"
    );
}

#[test]
fn authored_task_name_takes_precedence_over_source_directory_context() {
    let mut fixture = Fixture::two();
    fs::write(
        fixture.root.path().join("tasks/alpha/task.toml"),
        format!("{MANIFEST}\n[task]\nname = 'authored-name'\n"),
    )
    .unwrap();
    fixture.revision = commit(fixture.root.path());
    let source = fixture.source("alpha");
    let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    let imported =
        HarborImporter::import_acquired(&source, acquired, Some("source-default")).unwrap();
    assert_eq!(imported.package.id(), "authored-name");
}

#[test]
fn dataset_acquirer_honors_raised_entry_budgets_without_an_archive_ceiling() {
    let mut fixture = Fixture::new(vec!["alpha".to_owned()]);
    let data = fixture.root.path().join("tasks/alpha/data");
    fs::create_dir(&data).unwrap();
    for index in 0..10_001 {
        fs::write(data.join(format!("file-{index:05}")), b"x").unwrap();
    }
    fixture.revision = commit(fixture.root.path());
    let raised = HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 20_000,
    };
    let (lock, tasks) = acquire_dataset_lock(
        fixture.metadata(),
        &fixture.mappings(),
        &NativeSourceAcquirer,
        raised,
    )
    .unwrap();
    assert_eq!(
        reacquire_dataset_lock(&lock, &fixture.mappings(), &NativeSourceAcquirer, raised).unwrap(),
        tasks
    );
    assert!(
        acquire_dataset_lock(
            fixture.metadata(),
            &fixture.mappings(),
            &NativeSourceAcquirer,
            limits(),
        )
        .is_err(),
        "the caller's lower aggregate entry budget still applies"
    );
}

#[test]
fn large_opaque_git_input_locks_reacquires_and_materializes_through_disk_custody() {
    use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
    let hash_file = |path: &Path| {
        let mut file = fs::File::open(path).unwrap();
        let mut hash = Sha256::new();
        let mut buffer = [0_u8; 64 * 1024];
        loop {
            let read = file.read(&mut buffer).unwrap();
            if read == 0 {
                break;
            }
            hash.update(&buffer[..read]);
        }
        format!("{:x}", hash.finalize())
    };
    let mut fixture = Fixture::new(vec!["alpha".to_owned()]);
    let data = fixture
        .root
        .path()
        .join("tasks/alpha/environment/large.bin");
    let bytes = 128 * 1024 * 1024 + 1;
    let mut file = fs::File::create(&data).unwrap();
    file.set_len(bytes).unwrap();
    file.write_all(b"begin").unwrap();
    file.seek(SeekFrom::End(-3)).unwrap();
    file.write_all(b"end").unwrap();
    drop(file);
    let expected_sha256 = hash_file(&data);
    fixture.revision = commit(fixture.root.path());
    let limits = HarborDatasetSourceLimits {
        bytes: u64::MAX,
        entries: usize::MAX,
    };
    let (lock, tasks) = acquire_dataset_lock(
        fixture.metadata(),
        &fixture.mappings(),
        &NativeSourceAcquirer,
        limits,
    )
    .unwrap();
    let canonical = lock.to_json_bytes().unwrap();
    let digest = tasks[0].package.source_digest();
    let materialized = tasks[0].package.materialize_source().unwrap();
    let path = materialized.root().join("environment/large.bin");
    assert_eq!(fs::metadata(&path).unwrap().len(), bytes);
    assert_eq!(hash_file(&path), expected_sha256);
    // No test-side whole-file read can hide a capture/materialization buffer.
    let mut file = fs::File::open(path).unwrap();
    let mut edge = [0_u8; 5];
    file.read_exact(&mut edge).unwrap();
    assert_eq!(&edge, b"begin");
    file.seek(SeekFrom::End(-3)).unwrap();
    file.read_exact(&mut edge[..3]).unwrap();
    assert_eq!(&edge[..3], b"end");
    drop(file);
    drop(materialized);
    fs::remove_file(data).unwrap();
    fixture.revision = commit(fixture.root.path());
    let reopened = HarborDatasetLockV1::from_json_bytes(&canonical).unwrap();
    let repeated = reacquire_dataset_lock(
        &reopened,
        &fixture.mappings(),
        &NativeSourceAcquirer,
        limits,
    )
    .unwrap();
    assert_eq!(repeated[0].package.source_digest(), digest);
    assert_eq!(repeated, tasks);
    assert_eq!(reopened.to_json_bytes().unwrap(), canonical);
}
