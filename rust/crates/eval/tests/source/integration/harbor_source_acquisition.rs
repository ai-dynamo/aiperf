// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Ordered source-only acquisition from a synthetic pinned registry release.

use std::{collections::HashMap, fs, path::Path, process::Command};

use aiperf_eval::source::import::resolve_metadata_lock;
use aiperf_eval::source::import::{NativeSourceAcquirer, acquire_release_sources};

use aiperf_eval::model::wire::import::HarborDatasetMetadataLockV1;
use serde_json::json;

const URL: &str = "https://example.org/harbor/tasks.git";
const REGISTRY_COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

fn git(repository: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository)
        .args(args)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap().trim().to_owned()
}

fn registry_lock(commit: &str, second_commit: &str) -> HarborDatasetMetadataLockV1 {
    let registry = serde_json::to_vec(&json!([{
        "name": "synthetic", "version": "1.0", "description": "synthetic release",
        "tasks": [
            {"name": "first", "git_url": URL, "git_commit_id": commit, "path": "tasks/first"},
            {"name": "second", "git_url": URL, "git_commit_id": second_commit, "path": "tasks/second"}
        ]
    }])).unwrap();
    resolve_metadata_lock(
        &registry,
        "https://example.org/harbor/registry.git",
        REGISTRY_COMMIT,
        "synthetic",
        "1.0",
    )
    .unwrap()
}

#[cfg(unix)]
#[test]
fn a_sha256_git_task_root_uses_full_immutable_object_ids() {
    use aiperf_eval::source::import::{HarborSource, SourceAcquirer as _};
    let root = tempfile::tempdir().unwrap();
    git(root.path(), &["init", "--quiet", "--object-format=sha256"]);
    git(root.path(), &["config", "user.name", "Native Eval"]);
    git(
        root.path(),
        &["config", "user.email", "eval@example.invalid"],
    );
    let manifest = b"schema_version = '1.0'\n";
    fs::write(root.path().join("task.toml"), manifest).unwrap();
    fs::write(root.path().join("instruction.md"), "root task").unwrap();
    git(root.path(), &["add", "task.toml", "instruction.md"]);
    git(
        root.path(),
        &[
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "sha256 fixture",
        ],
    );
    let revision = git(root.path(), &["rev-parse", "HEAD"]);
    assert_eq!(revision.len(), 64);
    let source =
        HarborSource::pinned_git(root.path().to_string_lossy(), revision, "task.toml").unwrap();
    let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    assert_eq!(acquired.primary_bytes(), manifest);
}

#[cfg(unix)]
fn linked_git_task(
    links: &[(&str, &str)],
) -> (tempfile::TempDir, aiperf_eval::source::import::HarborSource) {
    use std::os::unix::fs::{PermissionsExt, symlink};
    let root = tempfile::tempdir().unwrap();
    git(root.path(), &["init", "--quiet"]);
    let task = root.path().join("task");
    fs::create_dir_all(task.join("bin")).unwrap();
    fs::create_dir_all(task.join("data/empty")).unwrap();
    fs::write(task.join("task.toml"), "schema_version = '1.0'\n").unwrap();
    fs::write(task.join("bin/run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    fs::set_permissions(task.join("bin/run.sh"), fs::Permissions::from_mode(0o755)).unwrap();
    fs::write(task.join("data/value"), "immutable bytes\n").unwrap();
    fs::write(root.path().join("outside"), "must not be copied").unwrap();
    for (name, target) in links {
        let path = task.join(name);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        symlink(target, path).unwrap();
    }
    git(root.path(), &["add", "task"]);
    git(
        root.path(),
        &[
            "-c",
            "user.name=Native Eval",
            "-c",
            "user.email=eval@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "link fixture",
        ],
    );
    let revision = git(root.path(), &["rev-parse", "HEAD"]);
    let source = aiperf_eval::source::import::HarborSource::pinned_git(
        root.path().to_string_lossy(),
        revision,
        "task/task.toml",
    )
    .unwrap();
    (root, source)
}

#[cfg(unix)]
#[test]
fn contained_git_links_materialize_regular_files_directories_and_modes() {
    use aiperf_eval::source::import::SourceAcquirer as _;
    use std::os::unix::fs::PermissionsExt;
    let (_root, source) = linked_git_task(&[
        ("run", "bin/run.sh"),
        ("alias-dir", "data"),
        ("instruction.md", "data/value"),
        ("second", "run"),
        ("relative", "alias-dir/../bin/run.sh"),
    ]);
    let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    let output = tempfile::tempdir().unwrap();
    acquired.materialize_into(output.path()).unwrap();
    assert_eq!(
        fs::read(output.path().join("instruction.md")).unwrap(),
        b"immutable bytes\n"
    );
    assert_eq!(
        fs::read(output.path().join("alias-dir/value")).unwrap(),
        b"immutable bytes\n"
    );
    for name in ["run", "second", "relative"] {
        let metadata = fs::symlink_metadata(output.path().join(name)).unwrap();
        assert!(metadata.is_file() && !metadata.file_type().is_symlink());
        assert_eq!(metadata.permissions().mode() & 0o777, 0o755);
        assert_eq!(
            fs::read(output.path().join(name)).unwrap(),
            b"#!/bin/sh\nexit 0\n"
        );
    }
    assert!(
        fs::symlink_metadata(output.path().join("alias-dir"))
            .unwrap()
            .is_dir()
    );
}

#[cfg(unix)]
#[test]
fn invalid_git_links_refuse_before_source_publication() {
    use aiperf_eval::source::import::SourceAcquirer as _;
    for target in [
        "/etc/passwd",
        "../outside",
        "missing",
        "bad",
        ".",
        "data/value/..",
        "data/value/",
    ] {
        let (_root, source) = linked_git_task(&[("bad", target)]);
        assert!(
            NativeSourceAcquirer.acquire_artifact(&source).is_err(),
            "{target:?}"
        );
    }
    let (_root, source) = linked_git_task(&[("a", "b"), ("b", "a")]);
    assert!(NativeSourceAcquirer.acquire_artifact(&source).is_err());
    let (_root, source) = linked_git_task(&[("data/self", "../data")]);
    assert!(NativeSourceAcquirer.acquire_artifact(&source).is_err());
}

#[cfg(unix)]
#[test]
fn git_link_resolution_matches_the_linux_stat_chain_bound() {
    use aiperf_eval::source::import::SourceAcquirer as _;
    for count in [40, 41] {
        let names = (0..count)
            .map(|index| format!("link-{index:02}"))
            .collect::<Vec<_>>();
        let targets = (0..count)
            .map(|index| {
                names
                    .get(index + 1)
                    .cloned()
                    .unwrap_or_else(|| "data/value".to_owned())
            })
            .collect::<Vec<_>>();
        let links = names
            .iter()
            .zip(&targets)
            .map(|(name, target)| (name.as_str(), target.as_str()))
            .collect::<Vec<_>>();
        let (_root, source) = linked_git_task(&links);
        assert_eq!(
            NativeSourceAcquirer.acquire_artifact(&source).is_ok(),
            count == 40,
            "{count} links"
        );
    }
}

#[test]
fn acquires_ordered_pinned_trees_after_head_moves() {
    let root = tempfile::tempdir().unwrap();
    let repository = root.path();
    git(repository, &["init"]);
    git(repository, &["config", "user.name", "Native Eval"]);
    git(
        repository,
        &["config", "user.email", "eval@example.invalid"],
    );
    for (name, instruction) in [("first", "alpha"), ("second", "beta")] {
        let task = repository.join("tasks").join(name);
        fs::create_dir_all(&task).unwrap();
        fs::write(task.join("task.toml"), instruction).unwrap();
        fs::write(task.join("instruction.md"), instruction).unwrap();
    }
    git(repository, &["add", "tasks"]);
    git(
        repository,
        &["-c", "commit.gpgsign=false", "commit", "-m", "pinned"],
    );
    let commit = git(repository, &["rev-parse", "HEAD"]);
    let lock = registry_lock(&commit, &commit);
    let mappings = HashMap::from([(URL.to_owned(), repository.to_string_lossy().into_owned())]);
    let mut observed = Vec::new();
    let acquire = |observed: &mut Vec<(u32, String)>| {
        acquire_release_sources(
            &lock,
            &mappings,
            &NativeSourceAcquirer,
            1024,
            20,
            |member, source| {
                observed.push((
                    member.ordinal(),
                    String::from_utf8(source.primary_bytes().to_vec()).unwrap(),
                ));
                Ok(())
            },
        )
        .unwrap()
    };
    let first = acquire(&mut observed);
    assert_eq!(observed, [(0, "alpha".to_owned()), (1, "beta".to_owned())]);
    assert_eq!(first.len(), 2);
    assert_eq!(first[0].name, "first");
    assert_eq!(first[1].ordinal, 1);
    assert_ne!(first[0].source_digest, first[1].source_digest);
    assert!(
        first
            .iter()
            .all(|record| record.source_bytes > 0 && record.source_entries == 2)
    );
    let mut budget_visits = 0;
    let one_byte_short = first.iter().map(|record| record.source_bytes).sum::<u64>() - 1;
    assert!(
        acquire_release_sources(
            &lock,
            &mappings,
            &NativeSourceAcquirer,
            one_byte_short,
            20,
            |_, _| {
                budget_visits += 1;
                Ok(())
            },
        )
        .is_err()
    );
    assert_eq!(
        budget_visits, 1,
        "the second member must exceed the aggregate budget"
    );

    fs::write(repository.join("tasks/first/task.toml"), "changed").unwrap();
    git(repository, &["add", "tasks"]);
    git(
        repository,
        &["-c", "commit.gpgsign=false", "commit", "-m", "moved HEAD"],
    );
    observed.clear();
    assert_eq!(acquire(&mut observed), first);
    assert_eq!(observed, [(0, "alpha".to_owned()), (1, "beta".to_owned())]);
}

#[test]
fn refuses_unmapped_or_missing_second_task_and_aggregate_overrun() {
    let root = tempfile::tempdir().unwrap();
    let repository = root.path();
    git(repository, &["init"]);
    git(repository, &["config", "user.name", "Native Eval"]);
    git(
        repository,
        &["config", "user.email", "eval@example.invalid"],
    );
    fs::create_dir_all(repository.join("tasks/first")).unwrap();
    fs::write(repository.join("tasks/first/task.toml"), "first").unwrap();
    git(repository, &["add", "tasks"]);
    git(
        repository,
        &["-c", "commit.gpgsign=false", "commit", "-m", "first only"],
    );
    let commit = git(repository, &["rev-parse", "HEAD"]);
    let lock = registry_lock(&commit, &commit);
    let mappings = HashMap::from([(URL.to_owned(), repository.to_string_lossy().into_owned())]);
    let mut visits = 0;
    assert!(
        acquire_release_sources(
            &lock,
            &HashMap::new(),
            &NativeSourceAcquirer,
            1024,
            20,
            |_, _| {
                visits += 1;
                Ok(())
            }
        )
        .is_err()
    );
    assert_eq!(visits, 0);
    assert!(
        acquire_release_sources(&lock, &mappings, &NativeSourceAcquirer, 4, 20, |_, _| {
            visits += 1;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(visits, 0);
    assert!(
        acquire_release_sources(&lock, &mappings, &NativeSourceAcquirer, 1024, 20, |_, _| {
            visits += 1;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(visits, 1);
}

/// A second `acquire --output` into an existing destination must name the
/// destination it refused to replace. The `lock` command and the V2
/// `acquire_selected` path both name their output path; this arm must not
/// say only "destination", so an operator staging several outputs could not
/// tell which one collided.
#[cfg(unix)]
#[test]
fn a_refused_source_publication_names_the_destination_it_would_not_replace() {
    use aiperf_eval::model::wire::import::HarborDatasetSourceLimits;
    use aiperf_eval::source::LockDocument;
    use aiperf_eval::source::source_tree;

    let root = tempfile::tempdir().unwrap();
    git(root.path(), &["init", "--quiet"]);
    fs::write(root.path().join("task.toml"), "schema_version = '1.0'\n").unwrap();
    fs::write(root.path().join("instruction.md"), "root task\n").unwrap();
    git(root.path(), &["add", "task.toml", "instruction.md"]);
    git(
        root.path(),
        &[
            "-c",
            "user.name=Native Eval",
            "-c",
            "user.email=eval@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            "commit",
            "--quiet",
            "-m",
            "source fixture",
        ],
    );
    let revision = git(root.path(), &["rev-parse", "HEAD"]);
    let registry = serde_json::to_vec(&json!([{
        "name": "synthetic", "version": "1.0", "description": "synthetic release",
        "tasks": [{"name": "only", "git_url": URL, "git_commit_id": revision, "path": "."}]
    }]))
    .unwrap();
    let lock = resolve_metadata_lock(
        &registry,
        "https://example.org/harbor/registry.git",
        REGISTRY_COMMIT,
        "synthetic",
        "1.0",
    )
    .unwrap();
    let lock_bytes = lock.to_json_bytes().unwrap();
    let document = LockDocument::Metadata(lock);
    let repositories =
        HashMap::from([(URL.to_owned(), root.path().to_string_lossy().into_owned())]);
    let limits = HarborDatasetSourceLimits {
        bytes: u64::MAX,
        entries: usize::MAX,
    };
    let staging_root = tempfile::tempdir().unwrap();
    let output = staging_root.path().join("staged");
    source_tree::acquire(&document, &lock_bytes, &repositories, limits, &output).unwrap();

    let error = source_tree::acquire(&document, &lock_bytes, &repositories, limits, &output)
        .expect_err("an existing destination is never replaced");
    let message = format!("{error:#}");
    assert!(
        message.contains(&output.display().to_string()),
        "the refusal names the destination it would not replace: {message}"
    );
    assert!(
        message.contains("unable to publish source artifact to")
            && message.contains("an existing entry is never replaced"),
        "the refusal must state the no-replace publication policy: {message}"
    );
}
