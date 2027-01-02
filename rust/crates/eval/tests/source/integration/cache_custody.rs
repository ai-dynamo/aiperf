// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real Git cache, filesystem custody and process locking proofs.

use aiperf_eval::source::import::NativeSourceAcquirer;
use aiperf_eval::source::import::{
    acquire_dataset_lock, reacquire_dataset_lock, resolve_metadata_lock,
};

use aiperf_eval::model::wire::import::{
    HarborDatasetLockV1, HarborDatasetMetadataLockV1, HarborDatasetSourceLimits,
};
use aiperf_eval::source::cache::integration_support::{
    BARE_CONFIG, GitFetch, ObjectFormat, WALL, acquire, atomic_exchange, check_deadline,
    child_directory, copy_exact_object, fd_path, fetch, fresh_repository, fsck, lock_url,
    missing_blobs, object_bytes, object_metadata, open_root, operation_deadline,
    private_object_modes, prune_quarantines, publish, read_at_bounded, read_cache_bytes,
    read_measured_metadata, run_git, sync_tree, sync_tree_with,
};
use aiperf_eval::source::cache::{CacheOptions, SourceCacheReceipt};
use sha2::{Digest, Sha256};
use std::thread::sleep;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::OsStr,
    fs::File,
    io::{Read, Seek, SeekFrom, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::{Duration, Instant},
};

fn git(repository: &Path, args: &[&str]) -> String {
    let output = Command::new("git")
        .arg("-C")
        .arg(repository)
        .args([
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "user.name=Cache Fixture",
            "-c",
            "user.email=cache@example.invalid",
        ])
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

fn fixture(filter: bool, format: ObjectFormat) -> (tempfile::TempDir, String, String) {
    let source = tempfile::tempdir().unwrap();
    let object_format = match format {
        ObjectFormat::Sha1 => "--object-format=sha1",
        ObjectFormat::Sha256 => "--object-format=sha256",
    };
    git(source.path(), &["init", "--quiet", object_format]);
    git(
        source.path(),
        &[
            "config",
            "uploadpack.allowFilter",
            if filter { "true" } else { "false" },
        ],
    );
    git(
        source.path(),
        &["config", "uploadpack.allowAnySHA1InWant", "true"],
    );
    std::fs::create_dir(source.path().join("task")).unwrap();
    std::fs::write(
        source.path().join("task/task.toml"),
        include_bytes!("../../../../aiperf/fixtures/harbor_samples/swe-style/known-good/task.toml"),
    )
    .unwrap();
    std::fs::write(
        source.path().join("task/instruction.md"),
        b"Fixture instruction\n",
    )
    .unwrap();
    for dir in ["environment", "tests", "solution"] {
        std::fs::create_dir(source.path().join("task").join(dir)).unwrap();
    }
    std::fs::write(
        source.path().join("task/environment/Dockerfile"),
        b"FROM scratch\nWORKDIR /testbed\n",
    )
    .unwrap();
    std::fs::write(
        source.path().join("task/tests/test.sh"),
        b"#!/bin/sh\nexit 0\n",
    )
    .unwrap();
    std::fs::write(
        source.path().join("task/solution/solve.sh"),
        b"#!/bin/sh\nexit 0\n",
    )
    .unwrap();
    // Unique incompressible-ish unrelated blob is never acquired by the sparse route.
    let bytes = (0..500_000_u32)
        .flat_map(|n| n.wrapping_mul(2654435761).to_le_bytes())
        .collect::<Vec<_>>();
    std::fs::write(source.path().join("unrelated.bin"), bytes).unwrap();
    git(source.path(), &["add", "."]);
    git(source.path(), &["commit", "--quiet", "-m", "cache fixture"]);
    let revision = git(source.path(), &["rev-parse", "HEAD"]);
    let url = format!("file://{}", source.path().display());
    (source, url, revision)
}

fn members(revision: &str) -> BTreeMap<&str, BTreeSet<&str>> {
    BTreeMap::from([(revision, BTreeSet::from(["task"]))])
}

fn private_tempdir() -> tempfile::TempDir {
    use std::os::unix::fs::PermissionsExt;
    // The walker refuses symlinked ancestors; macOS reaches TMPDIR
    // through the `/var` symlink, so start from its canonical name.
    tempfile::Builder::new()
        .permissions(std::fs::Permissions::from_mode(0o700))
        .tempdir_in(std::fs::canonicalize(std::env::temp_dir()).unwrap())
        .unwrap()
}

fn options(root: &Path, offline: bool) -> CacheOptions {
    CacheOptions {
        root: root.to_owned(),
        offline,
        allow_full_tree: false,
    }
}

fn cached(root: &Path, url: &str) -> PathBuf {
    root.join("git")
        .join(format!("{:x}.git", Sha256::digest(url.as_bytes())))
}

fn locked_metadata(revision: &str) -> HarborDatasetMetadataLockV1 {
    let registry = serde_json::to_vec(&serde_json::json!([{
        "name": "fixture", "version": "1.0", "description": "cache test", "tasks": [
            {"name": "task", "git_url": "https://example.invalid/tasks.git", "git_commit_id": revision, "path": "task"}
        ]
    }])).unwrap();
    resolve_metadata_lock(
        &registry,
        "https://example.invalid/registry.git",
        &"a".repeat(40),
        "fixture",
        "1.0",
    )
    .unwrap()
}

#[test]
fn repository_root_members_acquire_and_reopen_offline() {
    for format in [ObjectFormat::Sha1, ObjectFormat::Sha256] {
        let (source, url, revision) = fixture(true, format);
        let root_members = BTreeMap::from([(revision.as_str(), BTreeSet::from(["."]))]);
        let root = private_tempdir();
        let (cold, receipt) =
            acquire(&url, &root_members, &options(root.path(), false), None).unwrap();
        assert_eq!(receipt.fetch_commands, 2);
        assert!(!receipt.full_tree);
        let blob = git(source.path(), &["rev-parse", "HEAD:unrelated.bin"]);
        assert_eq!(git(cold.path(), &["cat-file", "-s", &blob]), "2000000");
        let (warm, receipt) =
            acquire(&url, &root_members, &options(root.path(), true), None).unwrap();
        assert_eq!(receipt.fetch_commands, 0);
        assert!(!receipt.repaired);
        assert_eq!(
            git(
                warm.path(),
                &[
                    "cat-file",
                    "blob",
                    &format!("{revision}:task/instruction.md")
                ]
            ),
            "Fixture instruction"
        );
    }
}

#[test]
fn root_lfs_attributes_survive_selected_subtree_cache_and_offline_reopening() {
    for format in [ObjectFormat::Sha1, ObjectFormat::Sha256] {
        let (source, url, _) = fixture(true, format);
        std::fs::write(source.path().join(".gitattributes"), b"*.bin filter=lfs\n").unwrap();
        git(source.path(), &["add", ".gitattributes"]);
        git(
            source.path(),
            &["commit", "--quiet", "-m", "root attributes"],
        );
        let revision = git(source.path(), &["rev-parse", "HEAD"]);
        let root = private_tempdir();
        let (cold, _) = acquire(
            &url,
            &members(&revision),
            &options(root.path(), false),
            None,
        )
        .unwrap();
        let object = format!("{revision}:.gitattributes");
        assert_eq!(
            git(cold.path(), &["cat-file", "blob", &object]),
            "*.bin filter=lfs"
        );
        drop(source);
        let (warm, receipt) =
            acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap();
        assert_eq!(receipt.fetch_commands, 0);
        assert_eq!(
            git(warm.path(), &["cat-file", "blob", &object]),
            "*.bin filter=lfs"
        );
    }
}

#[test]
fn contained_links_survive_cold_cache_and_source_free_offline_reacquisition() {
    use aiperf_eval::source::import::{HarborSource, NativeSourceAcquirer, SourceAcquirer as _};
    use std::os::unix::fs::symlink;
    let (source, url, _) = fixture(true, ObjectFormat::Sha1);
    symlink(
        "instruction.md",
        source.path().join("task/instruction-alias"),
    )
    .unwrap();
    symlink("tests", source.path().join("task/test-alias")).unwrap();
    git(source.path(), &["add", "task"]);
    git(
        source.path(),
        &["commit", "--quiet", "-m", "contained links"],
    );
    let revision = git(source.path(), &["rev-parse", "HEAD"]);
    let root = private_tempdir();
    let (cold, _) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let pinned = |repository: &Path| {
        HarborSource::pinned_git(
            repository.to_string_lossy(),
            revision.clone(),
            "task/task.toml",
        )
        .unwrap()
    };
    let expected = NativeSourceAcquirer
        .acquire_artifact(&pinned(cold.path()))
        .unwrap();
    drop(source);
    let (warm, receipt) =
        acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap();
    assert_eq!(receipt.fetch_commands, 0);
    let observed = NativeSourceAcquirer
        .acquire_artifact(&pinned(warm.path()))
        .unwrap();
    assert_eq!(expected.source_digest(), observed.source_digest());
    assert_eq!(
        expected.harbor_sha256().unwrap(),
        observed.harbor_sha256().unwrap()
    );
    let output = private_tempdir();
    observed.materialize_into(output.path()).unwrap();
    assert_eq!(
        std::fs::read(output.path().join("instruction-alias")).unwrap(),
        b"Fixture instruction\n"
    );
    assert!(
        std::fs::symlink_metadata(output.path().join("test-alias"))
            .unwrap()
            .is_dir()
    );
}

#[test]
fn mixed_object_formats_refuse_before_creating_cache() {
    let root = private_tempdir();
    let cache = root.path().join("absent");
    let sha1 = "a".repeat(40);
    let sha256 = "b".repeat(64);
    let members = BTreeMap::from([
        (sha1.as_str(), BTreeSet::from(["task"])),
        (sha256.as_str(), BTreeSet::from(["task"])),
    ]);
    let error = acquire(
        "https://example.invalid/tasks.git",
        &members,
        &options(&cache, false),
        None,
    )
    .unwrap_err();
    assert!(error.to_string().contains("one Git object format"));
    assert!(!cache.exists());
}

#[test]
#[ignore = "isolated transport fixture process"]
fn network_transport_fixture_helper() {
    use aiperf_eval::source::import::{HarborSource, SourceAcquirer};
    let url = std::env::var("AIPERF_CACHE_TRANSPORT_URL").unwrap();
    let revision = std::env::var("AIPERF_CACHE_TRANSPORT_REVISION").unwrap();
    let root = private_tempdir();
    let (repository, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    assert_eq!(receipt.fetch_commands, 2);
    let source = HarborSource::pinned_git(
        repository.path().to_str().unwrap(),
        revision,
        "task/task.toml",
    )
    .unwrap();
    let acquired = NativeSourceAcquirer.acquire_artifact(&source).unwrap();
    assert_eq!(
        acquired.read("instruction.md").unwrap(),
        b"Fixture instruction\n"
    );
}

#[test]
fn admitted_network_forms_reach_exact_git_fetch_arguments_with_local_fixture_objects() {
    use std::os::unix::fs::PermissionsExt;
    let (_source, source_url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    let script = root.path().join("transport-git");
    let log = root.path().join("fetch-argv.jsonl");
    let real = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .map(|path| path.join("git"))
        .find(|path| path.is_file())
        .unwrap();
    std::fs::write(&script, b"#!/usr/bin/python3 -I\nimport json, os, subprocess, sys\nargs = sys.argv[1:]\nif 'fetch' in args:\n    assert args[-1] == os.environ['AIPERF_CACHE_TRANSPORT_URL']\n    with open(os.environ['AIPERF_CACHE_TRANSPORT_LOG'], 'a') as log:\n        log.write(json.dumps(args) + '\\n')\n    args[-1] = os.environ['AIPERF_CACHE_TRANSPORT_SOURCE']\nsys.exit(subprocess.run([os.environ['AIPERF_CACHE_REAL_GIT']] + args).returncode)\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    for url in [
        "https://fixture.invalid/repo.git",
        "http://fixture.invalid/repo.git",
        "ssh://git@fixture.invalid:2222/repo.git",
        "git://fixture.invalid/repo.git",
        "git@fixture.invalid:repo.git",
    ] {
        let status = run_exact_child(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!(
                        "{}::network_transport_fixture_helper",
                        module_path!().split_once("::").unwrap().1
                    ),
                    "--ignored",
                    "--nocapture",
                ])
                .env("AIPERF_CACHE_TEST_GIT", &script)
                .env("AIPERF_CACHE_REAL_GIT", &real)
                .env("AIPERF_CACHE_TRANSPORT_URL", url)
                .env("AIPERF_CACHE_TRANSPORT_SOURCE", &source_url)
                .env("AIPERF_CACHE_TRANSPORT_REVISION", &revision)
                .env("AIPERF_CACHE_TRANSPORT_LOG", &log),
        );
        assert!(status.success(), "{url}");
    }
    let rows = std::fs::read_to_string(log)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Vec<String>>(line).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(rows.len(), 10);
    for args in rows {
        for protocol in ["https", "http", "ssh", "git"] {
            assert!(args.contains(&format!("protocol.{protocol}.allow=always")));
        }
        assert!(args.contains(&"protocol.allow=never".to_owned()));
    }
}

#[test]
fn uppercase_sha1_and_sha256_sources_with_links_survive_cold_and_offline_cache() {
    use aiperf_eval::source::import::{HarborSource, SourceAcquirer};
    for format in [ObjectFormat::Sha1, ObjectFormat::Sha256] {
        let (source, url, _) = fixture(true, format);
        std::os::unix::fs::symlink("instruction.md", source.path().join("task/alias.md")).unwrap();
        std::os::unix::fs::symlink("tests", source.path().join("task/test-copy")).unwrap();
        git(source.path(), &["add", "task"]);
        git(
            source.path(),
            &["commit", "--quiet", "-m", "contained links"],
        );
        let revision = git(source.path(), &["rev-parse", "HEAD"]).to_ascii_uppercase();
        let root = private_tempdir();
        let (cold, receipt) = acquire(
            &url,
            &members(&revision),
            &options(root.path(), false),
            None,
        )
        .unwrap();
        assert_eq!(receipt.fetch_commands, 2);
        let expected_format = match format {
            ObjectFormat::Sha1 => "sha1",
            ObjectFormat::Sha256 => "sha256",
        };
        assert_eq!(
            git(cold.path(), &["rev-parse", "--show-object-format"]),
            expected_format
        );
        assert_eq!(
            std::fs::read(cold.path().join("config")).unwrap(),
            format.config()
        );
        assert_eq!(
            std::fs::read(cached(root.path(), &url).join("config")).unwrap(),
            format.config()
        );
        let source_ref =
            HarborSource::pinned_git(cold.path().to_str().unwrap(), &revision, "task/task.toml")
                .unwrap();
        let acquired = NativeSourceAcquirer.acquire_artifact(&source_ref).unwrap();
        assert_eq!(acquired.read("alias.md").unwrap(), b"Fixture instruction\n");
        assert_eq!(
            acquired.read("test-copy/test.sh").unwrap(),
            b"#!/bin/sh\nexit 0\n"
        );
        let mappings = std::collections::HashMap::from([(
            "https://example.invalid/tasks.git".to_owned(),
            cold.path().to_str().unwrap().to_owned(),
        )]);
        let limits = HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 100,
        };
        let (lock, tasks) = acquire_dataset_lock(
            locked_metadata(&revision),
            &mappings,
            &NativeSourceAcquirer,
            limits,
        )
        .unwrap();
        drop(cold);
        drop(source);
        let (warm, receipt) =
            acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap();
        assert_eq!(receipt.fetch_commands, 0);
        assert_eq!(
            git(warm.path(), &["rev-parse", "--show-object-format"]),
            expected_format
        );
        let mappings = std::collections::HashMap::from([(
            "https://example.invalid/tasks.git".to_owned(),
            warm.path().to_str().unwrap().to_owned(),
        )]);
        assert_eq!(
            reacquire_dataset_lock(&lock, &mappings, &NativeSourceAcquirer, limits).unwrap(),
            tasks
        );
    }
}

#[test]
fn cold_sparse_then_warm_offline_has_zero_fetches_and_rechecks_lock() {
    cold_sparse_roundtrip(ObjectFormat::Sha1);
}

#[test]
fn sha256_cold_sparse_then_warm_offline_rechecks_lock() {
    cold_sparse_roundtrip(ObjectFormat::Sha256);
}

fn cold_sparse_roundtrip(format: ObjectFormat) {
    let (_source, url, revision) = fixture(true, format);
    let root = private_tempdir();
    let (cold, cold_receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    assert_eq!(cold_receipt.fetch_commands, 2);
    assert!(cold_receipt.received_object_bytes > 0 && cold_receipt.received_object_bytes < 100_000);
    let unrelated = git(_source.path(), &["rev-parse", "HEAD:unrelated.bin"]);
    let missing = run_git(
        cold.path(),
        &["cat-file", "-e", &unrelated],
        None,
        Instant::now() + WALL,
        None,
    )
    .unwrap();
    assert!(
        !missing.status.success(),
        "unrelated corpus blob must stay absent"
    );
    let map = std::collections::HashMap::from([(
        "https://example.invalid/tasks.git".to_owned(),
        cold.path().to_str().unwrap().to_owned(),
    )]);
    let limits = HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 100,
    };
    let (lock, _) = acquire_dataset_lock(
        locked_metadata(&revision),
        &map,
        &NativeSourceAcquirer,
        limits,
    )
    .unwrap();
    // Remove the source entirely: any attempted network/local fetch must fail.
    drop(_source);
    let (warm, receipt) =
        acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap();
    assert_eq!(receipt.fetch_commands, 0);
    assert_eq!(receipt.received_object_bytes, 0);
    let map = std::collections::HashMap::from([(
        "https://example.invalid/tasks.git".to_owned(),
        warm.path().to_str().unwrap().to_owned(),
    )]);
    assert_eq!(
        reacquire_dataset_lock(&lock, &map, &NativeSourceAcquirer, limits)
            .unwrap()
            .len(),
        1
    );
    println!(
        "source-cache cold={} warm=0 wire-bytes-unmeasured",
        cold_receipt.received_object_bytes
    );
}

#[test]
fn filtered_fetch_removes_promisor_routing_before_missing_blob_probe() {
    let (source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let deadline = operation_deadline();
    let repository = fresh_repository(ObjectFormat::Sha1, deadline).unwrap();
    let root = private_tempdir();
    let mut receipt = SourceCacheReceipt::default();
    fetch(
        repository.path(),
        &mut GitFetch::new(&url, None),
        &[&revision],
        ObjectFormat::Sha1,
        true,
        &options(root.path(), false),
        deadline,
        &mut receipt,
    )
    .unwrap();
    assert_eq!(
        std::fs::read(repository.path().join("config")).unwrap(),
        BARE_CONFIG
    );
    let blob = git(source.path(), &["rev-parse", "HEAD:task/task.toml"]);
    assert_eq!(
        missing_blobs(repository.path(), &BTreeSet::from([blob.clone()]), deadline).unwrap(),
        vec![blob]
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn transient_fetch_retries_are_bounded_and_backed_off() {
    use std::os::unix::fs::PermissionsExt;
    let root = private_tempdir();
    let script = root.path().join("transient-git");
    let count = root.path().join("trials");
    let real = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .map(|p| p.join("git"))
        .find(|p| p.is_file())
        .unwrap();
    std::fs::write(&script, b"#!/usr/bin/python3 -I\nimport os, pathlib, subprocess, sys\nargs = sys.argv[1:]\nif 'fetch' in args:\n    count = pathlib.Path(os.environ['AIPERF_CACHE_TEST_ATTEMPTS'])\n    n = int(count.read_text()) + 1 if count.exists() else 1\n    count.write_text(str(n))\n    config = pathlib.Path(args[1]) / 'config'\n    if n > 1 and b'promisor' in config.read_bytes():\n        sys.stderr.write('untrusted routing survived failed fetch\\n')\n        sys.exit(1)\n    if n < 3 or os.environ.get('AIPERF_CACHE_TEST_ALWAYS_FAIL') == '1':\n        with config.open('a') as f:\n            f.write('\\n[remote]\\npromisor = true\\n')\n        sys.stderr.write('error: 503\\n')\n        sys.exit(1)\nsys.exit(subprocess.run([os.environ['AIPERF_CACHE_REAL_GIT']] + args).returncode)\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    for always_fail in [false, true] {
        if count.exists() {
            std::fs::remove_file(&count).unwrap();
        }
        let start = Instant::now();
        // The exhausted-retry child deliberately fails. Retain its output
        // for unexpected outcomes without printing a false suite failure.
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::filtered_fetch_removes_promisor_routing_before_missing_blob_probe",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ])
            .env("AIPERF_CACHE_TEST_GIT", &script)
            .env("AIPERF_CACHE_REAL_GIT", &real)
            .env("AIPERF_CACHE_TEST_ATTEMPTS", &count)
            .env(
                "AIPERF_CACHE_TEST_ALWAYS_FAIL",
                if always_fail { "1" } else { "0" },
            )
            .output()
            .unwrap();
        assert_eq!(
            output.status.success(),
            !always_fail,
            "retry child (always_fail={always_fail}): {output:?}"
        );
        if always_fail {
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("exact locked source fetch failed"),
                "retry child failed for an unexpected reason: {output:?}"
            );
        }
        assert_eq!(std::fs::read_to_string(&count).unwrap(), "3");
        assert!(start.elapsed() >= Duration::from_secs(3));
        assert!(start.elapsed() < WALL);
    }
}

#[test]
#[ignore = "isolated process for umask policy"]
fn cache_umask_helper() {
    let mask = libc::mode_t::from_str_radix(&std::env::var("AIPERF_CACHE_TEST_UMASK").unwrap(), 8)
        .unwrap();
    // SAFETY: only this isolated, single-test process changes its process-wide umask.
    unsafe { libc::umask(mask) };
    let (source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    let (cold, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    assert_eq!(receipt.fetch_commands, 2);
    fn check_modes(path: &Path) {
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let metadata = entry.metadata().unwrap();
            assert_eq!(
                metadata.mode() & 0o777,
                if metadata.is_dir() { 0o700 } else { 0o600 },
                "{}",
                entry.path().display()
            );
            if metadata.is_dir() {
                check_modes(&entry.path());
            }
        }
    }
    check_modes(root.path());
    drop(cold);
    drop(source);
    let (_, warm) = acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap();
    assert_eq!(warm.fetch_commands, 0);
    assert_eq!(warm.received_object_bytes, 0);
    assert!(!warm.repaired);
    cold_sparse_then_warm_offline_has_zero_fetches_and_rechecks_lock();
}

#[test]
fn cache_publish_and_offline_hit_are_umask_independent() {
    for mask in ["0002", "0022"] {
        let status = run_exact_child(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!(
                        "{}::cache_umask_helper",
                        module_path!().split_once("::").unwrap().1
                    ),
                    "--ignored",
                    "--nocapture",
                ])
                .env("AIPERF_CACHE_TEST_UMASK", mask),
        );
        assert!(
            status.success(),
            "cache publish and offline hit must work under umask {mask}"
        );
    }
}

#[test]
fn poisoned_blob_refuses_offline_and_repairs_online() {
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    let (_cold, _) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let pack = std::fs::read_dir(cached(root.path(), &url).join("objects/pack"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "pack"))
        .unwrap();
    let mut bytes = std::fs::read(&pack).unwrap();
    bytes[20] ^= 0xff;
    std::fs::write(pack, bytes).unwrap();
    let error = acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap_err();
    assert!(error.to_string().contains("poisoned"));
    let (_, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    assert!(receipt.repaired);
    assert!(receipt.fetch_commands > 0);
}

#[test]
fn hostile_config_is_ignored_and_alternates_never_reach_git() {
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let cache = cached(root.path(), &url);
    let marker = root.path().join("executed");
    std::fs::write(
        cache.join("config"),
        format!(
            "INVALID CACHE CONFIG\n[core]\nsshCommand = touch {}\n[include]\npath = /nonexistent/hostile\n",
            marker.display()
        ),
    )
    .unwrap();
    let (_, receipt) =
        acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap();
    assert_eq!(receipt.fetch_commands, 0);
    assert!(!marker.exists());
    std::fs::write(
        cache.join("objects/info/alternates"),
        format!("{}\n", _source.path().join(".git/objects").display()),
    )
    .unwrap();
    assert!(
        acquire(&url, &members(&revision), &options(root.path(), true), None)
            .unwrap_err()
            .to_string()
            .contains("poisoned")
    );
}

#[test]
fn cold_offline_and_symlink_cache_root_refuse() {
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    assert!(
        acquire(&url, &members(&revision), &options(root.path(), true), None)
            .unwrap_err()
            .to_string()
            .contains("--offline")
    );
    let target = private_tempdir();
    std::os::unix::fs::symlink(target.path(), root.path().join("link")).unwrap();
    let error = acquire(
        &url,
        &members(&revision),
        &options(&root.path().join("link"), false),
        None,
    )
    .unwrap_err();
    let message = format!("{error:#}");
    assert!(message.contains(root.path().join("link").to_str().unwrap()));
    assert!(message.contains("AIPERF_CACHE_DIR") && message.contains("--cache-dir"));
    assert_eq!(std::fs::read_dir(target.path()).unwrap().count(), 0);
}

#[test]
fn root_walk_refuses_symlinked_ancestors_and_keeps_the_leaf_owner_private() {
    use std::os::unix::fs::PermissionsExt;
    let root = private_tempdir();
    let target = private_tempdir();
    std::os::unix::fs::symlink(target.path(), root.path().join("link")).unwrap();
    let error = open_root(&root.path().join("link/cache")).unwrap_err();
    // The refusal names the link and the real path to use (macOS
    // `/tmp/…` points the operator at `/private/tmp/…`).
    assert_eq!(
        error.to_string(),
        format!(
            "{} is a symlink; pass its real path {} instead",
            root.path().join("link").display(),
            std::fs::canonicalize(target.path())
                .unwrap()
                .join("cache")
                .display()
        )
    );
    assert_eq!(
        std::fs::read_dir(target.path()).unwrap().count(),
        0,
        "a symlinked ancestor is never traversed"
    );

    // Shared-ancestor admission is platform-specific; the leaf remains
    // owner-private everywhere. The checks below preserve the Linux procfs
    // confinement exception and the stricter path-only host posture.
    let shared = root.path().join("shared");
    std::fs::create_dir(&shared).unwrap();
    std::fs::set_permissions(&shared, std::fs::Permissions::from_mode(0o770)).unwrap();
    // Linux anchors every later cache access through /proc/<pid>/fd, so a
    // shared non-sticky ancestor is admitted (and labelled by a warning);
    // macOS re-resolves paths and still refuses it before creating anything.
    if cfg!(target_os = "linux") {
        open_root(&shared.join("cache")).unwrap();
        let leaf = std::fs::symlink_metadata(shared.join("cache")).unwrap();
        assert!(leaf.is_dir());
        assert_eq!(leaf.permissions().mode() & 0o7777, 0o700);
    } else {
        let error = open_root(&shared.join("cache")).unwrap_err();
        assert!(
            error.to_string().contains("writable by group or others"),
            "{error:#}"
        );
        assert!(!shared.join("cache").exists());
    }
    // The cache root itself is never shared, on any platform.
    std::fs::create_dir_all(shared.join("exposed")).unwrap();
    std::fs::set_permissions(
        shared.join("exposed"),
        std::fs::Permissions::from_mode(0o770),
    )
    .unwrap();
    let error = open_root(&shared.join("exposed")).unwrap_err();
    assert!(
        error.to_string().contains("writable by group or others"),
        "{error:#}"
    );

    let sticky = root.path().join("sticky");
    std::fs::create_dir(&sticky).unwrap();
    std::fs::set_permissions(&sticky, std::fs::Permissions::from_mode(0o1777)).unwrap();
    open_root(&sticky.join("cache")).unwrap();
    let leaf = std::fs::symlink_metadata(sticky.join("cache")).unwrap();
    assert!(leaf.is_dir());
    assert_eq!(leaf.permissions().mode() & 0o7777, 0o700);
}

#[test]
fn unsupported_filter_needs_explicit_labelled_full_tree_opt_in() {
    let (_source, url, revision) = fixture(false, ObjectFormat::Sha1);
    let root = private_tempdir();
    assert!(
        acquire(
            &url,
            &members(&revision),
            &options(root.path(), false),
            None
        )
        .unwrap_err()
        .to_string()
        .contains("does not support blobless")
    );
    let mut policy = options(root.path(), false);
    policy.allow_full_tree = true;
    let (_, receipt) = acquire(&url, &members(&revision), &policy, None).unwrap();
    assert!(receipt.full_tree);
    assert!(receipt.received_object_bytes > 100_000);
    assert!(acquire(&url, &members(&revision), &options(root.path(), true), None).is_err());
}

#[test]
#[ignore = "public GitHub egress and a pinned executable lock required"]
fn full_catalog_network_cold_then_offline_warm() {
    assert_eq!(
        std::env::var("AIPERF_E2E_PUBLIC_EGRESS").as_deref(),
        Ok("1")
    );
    let path = PathBuf::from(std::env::var_os("AIPERF_E2E_CACHE_LOCK").expect("pinned lock path"));
    let bytes = aiperf_eval::source::read_bounded_lock(&path, 16 * 1024 * 1024).unwrap();
    let lock = HarborDatasetLockV1::from_json_bytes(&bytes).unwrap();
    assert_eq!(lock.members().len(), 500);
    assert_eq!(
        lock.digest_sha256(),
        "a34f12a992f32b6423ec342baf26741757f152231afe9c366f9039e59097306a"
    );
    let cache = private_tempdir();
    let limits = HarborDatasetSourceLimits {
        bytes: 536870912,
        entries: 100000,
    };
    let cold = aiperf_eval::source::acquire_repositories_with_options(
        lock.metadata(),
        &[],
        true,
        &options(cache.path(), false),
        None,
    )
    .unwrap();
    assert!(
        cold.receipts
            .iter()
            .all(|r| r.fetch_commands > 0 && !r.full_tree)
    );
    let downloaded = cold
        .receipts
        .iter()
        .map(|r| r.received_object_bytes)
        .sum::<u64>();
    assert!(
        downloaded > 0 && downloaded < 536870912,
        "cold acquisition must be far below 13.7GB"
    );
    assert_eq!(
        reacquire_dataset_lock(&lock, &cold.mappings, &NativeSourceAcquirer, limits)
            .unwrap()
            .len(),
        500
    );
    println!(
        "COLD lock={} receipt={}",
        lock.digest_sha256(),
        serde_json::to_string(&cold.receipts).unwrap()
    );
    drop(cold);
    let warm = aiperf_eval::source::acquire_repositories_with_options(
        lock.metadata(),
        &[],
        true,
        &options(cache.path(), true),
        None,
    )
    .unwrap();
    assert!(
        warm.receipts
            .iter()
            .all(|r| r.fetch_commands == 0 && r.received_object_bytes == 0)
    );
    assert_eq!(
        reacquire_dataset_lock(&lock, &warm.mappings, &NativeSourceAcquirer, limits)
            .unwrap()
            .len(),
        500
    );
    println!(
        "OFFLINE-WARM verified=500 receipt={}",
        serde_json::to_string(&warm.receipts).unwrap()
    );
}

#[test]
fn missing_promised_trees_refuse_offline_and_refetch_online() {
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    let (cold, _) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let pack = run_git(
        cold.path(),
        &["pack-objects", "--stdout"],
        Some(format!("{revision}\n").as_bytes()),
        Instant::now() + WALL,
        None,
    )
    .unwrap();
    assert!(pack.status.success());
    let cache = cached(root.path(), &url);
    let pack_dir = cache.join("objects/pack");
    // Replace all cached packs with a valid promisor pack containing only the commit.
    // fsck permits its promised but missing tree; member validation must not.
    for entry in std::fs::read_dir(&pack_dir).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    let indexed = run_git(
        cold.path(),
        &["index-pack", "--stdin"],
        Some(&pack.stdout),
        Instant::now() + WALL,
        None,
    )
    .unwrap();
    assert!(indexed.status.success());
    let id = std::str::from_utf8(indexed.stdout.trim_ascii())
        .unwrap()
        .split_whitespace()
        .last()
        .unwrap();
    for extension in ["pack", "idx"] {
        std::fs::copy(
            cold.path()
                .join("objects/pack")
                .join(format!("pack-{id}.{extension}")),
            pack_dir.join(format!("pack-{id}.{extension}")),
        )
        .unwrap();
    }
    std::fs::write(pack_dir.join(format!("pack-{id}.promisor")), b"").unwrap();
    assert!(
        acquire(&url, &members(&revision), &options(root.path(), true), None)
            .unwrap_err()
            .to_string()
            .contains("--offline")
    );
    let (_, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    assert!(receipt.repaired);
    assert!(receipt.fetch_commands > 0);
}

#[test]
fn localized_ambient_diagnostics_cannot_bypass_sparse_refusal() {
    use std::os::unix::fs::PermissionsExt;
    let root = private_tempdir();
    let script = root.path().join("localized-git");
    let real = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .map(|p| p.join("git"))
        .find(|p| p.is_file())
        .unwrap();
    std::fs::write(&script, b"#!/usr/bin/python3 -I\nimport os, subprocess, sys\np = subprocess.run([os.environ['AIPERF_CACHE_REAL_GIT']] + sys.argv[1:], input=sys.stdin.buffer.read(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)\nerr = p.stderr\nif os.environ.get('LC_ALL') != 'C' or os.environ.get('LANGUAGE') != 'C':\n    err = err.replace(b'filtering not recognized by server, ignoring', b'filtrage non reconnu, ignore')\nsys.stdout.buffer.write(p.stdout)\nsys.stderr.buffer.write(err)\nsys.exit(p.returncode)\n").unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::unsupported_filter_needs_explicit_labelled_full_tree_opt_in",
                    module_path!().split_once("::").unwrap().1
                ),
                "--nocapture",
            ])
            .env("AIPERF_CACHE_TEST_GIT", &script)
            .env("AIPERF_CACHE_REAL_GIT", real)
            .env("LC_ALL", "fr_FR.UTF-8")
            .env("LANGUAGE", "fr"),
    );
    assert!(
        status.success(),
        "sparse refusal must use deterministic diagnostics"
    );
}

fn republish_and_reopen(
    root: &Path,
    url: &str,
    revision: &str,
    source: tempfile::TempDir,
    receipt: &SourceCacheReceipt,
) -> tempfile::TempDir {
    let directory = open_root(root).unwrap();
    let directory = child_directory(&directory, "git", false).unwrap();
    let name = format!("{:x}.git", Sha256::digest(url.as_bytes()));
    publish(
        &directory,
        &name,
        source.path(),
        ObjectFormat::Sha1,
        receipt,
        true,
        Instant::now() + WALL,
    )
    .unwrap();
    drop(source);
    let (warm, warm_receipt) =
        acquire(url, &members(revision), &options(root, true), None).unwrap();
    assert_eq!(warm_receipt.fetch_commands, 0);
    assert!(!warm_receipt.repaired);
    publish(
        &directory,
        &name,
        warm.path(),
        ObjectFormat::Sha1,
        &warm_receipt,
        true,
        Instant::now() + WALL,
    )
    .unwrap();
    drop(warm);
    let (reopened, receipt) = acquire(url, &members(revision), &options(root, true), None).unwrap();
    assert_eq!(receipt.fetch_commands, 0);
    assert!(!receipt.repaired);
    reopened
}

#[test]
#[ignore = "large disk-backed cache byte witness"]
fn objects_above_one_gib_publish_reopen_and_republish_without_a_payload_ceiling() {
    use flate2::{Compression, write::ZlibEncoder};
    use sha1::Sha1;
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    let (cold, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let length = 1024 * 1024 * 1024_u64 + 1;
    let header = format!("blob {length}\0");
    let mut hash = Sha1::new();
    hash.update(header.as_bytes());
    let temporary = tempfile::NamedTempFile::new_in(cold.path()).unwrap();
    let mut encoded = ZlibEncoder::new(temporary.as_file(), Compression::none());
    encoded.write_all(header.as_bytes()).unwrap();
    let buffer = [0; 64 * 1024];
    let mut remaining = length;
    while remaining != 0 {
        let count = remaining.min(buffer.len() as u64) as usize;
        hash.update(&buffer[..count]);
        encoded.write_all(&buffer[..count]).unwrap();
        remaining -= count as u64;
    }
    encoded.finish().unwrap();
    let oid = format!("{:x}", hash.finalize());
    let directory = cold.path().join("objects").join(&oid[..2]);
    std::fs::create_dir_all(&directory).unwrap();
    temporary.persist(directory.join(&oid[2..])).unwrap();
    assert!(object_bytes(cold.path(), false).unwrap() > length);
    fsck(cold.path(), Instant::now() + WALL).unwrap();
    let reopened = republish_and_reopen(root.path(), &url, &revision, cold, &receipt);
    assert_eq!(
        git(reopened.path(), &["cat-file", "-s", &oid]),
        length.to_string()
    );
}

#[test]
#[ignore = "large on-disk cache object-count witness"]
fn more_than_two_hundred_thousand_objects_survive_publication_and_quarantine_cleanup() {
    use flate2::{Compression, write::ZlibEncoder};
    use sha1::Sha1;
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    let (cold, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let mut last = String::new();
    for index in 0..200_001_u32 {
        let payload = index.to_le_bytes();
        let header = b"blob 4\0";
        let mut hash = Sha1::new();
        hash.update(header);
        hash.update(payload);
        let oid = format!("{:x}", hash.finalize());
        let directory = cold.path().join("objects").join(&oid[..2]);
        std::fs::create_dir_all(&directory).unwrap();
        let file = File::create(directory.join(&oid[2..])).unwrap();
        let mut encoded = ZlibEncoder::new(file, Compression::fast());
        encoded.write_all(header).unwrap();
        encoded.write_all(&payload).unwrap();
        encoded.finish().unwrap();
        last = oid;
    }
    fsck(cold.path(), Instant::now() + WALL).unwrap();
    let reopened = republish_and_reopen(root.path(), &url, &revision, cold, &receipt);
    assert_eq!(git(reopened.path(), &["cat-file", "-s", &last]), "4");
}

#[test]
#[ignore = "large real Git tree metadata witness"]
fn tree_metadata_above_sixteen_mib_reaches_the_actual_cache_consumer() {
    let (source, url, _) = fixture(true, ObjectFormat::Sha1);
    let mut input = tempfile::tempfile().unwrap();
    input.write_all(b"blob\nmark :1\ndata 1\nx\ncommit refs/heads/large-metadata\ncommitter Cache Fixture <cache@example.invalid> 1 +0000\ndata 8\nmetadata\nfrom HEAD\n").unwrap();
    let suffix = "x".repeat(180);
    for index in 0..100_001_u32 {
        writeln!(input, "M 100644 :1 task/large/{index:08}-{suffix}").unwrap();
    }
    input.write_all(b"\ndone\n").unwrap();
    input.seek(SeekFrom::Start(0)).unwrap();
    let output = Command::new("git")
        .arg("-C")
        .arg(source.path())
        .args(["-c", "core.hooksPath=/dev/null", "fast-import", "--quiet"])
        .stdin(Stdio::from(input))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let revision = git(source.path(), &["rev-parse", "refs/heads/large-metadata"]);
    let root = private_tempdir();
    let (cold, receipt) = acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    let listing = run_git(
        cold.path(),
        &["ls-tree", "-r", "-z", &format!("{revision}:task")],
        None,
        Instant::now() + WALL,
        None,
    )
    .unwrap();
    assert!(listing.status.success());
    assert!(listing.stdout.len() > 16 * 1024 * 1024);
    assert!(listing.stdout.split(|byte| *byte == 0).count() > 100_001);
    drop(listing);
    let reopened = republish_and_reopen(root.path(), &url, &revision, cold, &receipt);
    assert_eq!(
        git(reopened.path(), &["cat-file", "-t", &revision]),
        "commit"
    );
}

#[test]
fn measured_metadata_rejects_growth_shrinkage_and_accepts_large_output() {
    let mut file = tempfile::tempfile().unwrap();
    let length = 16 * 1024 * 1024_u64 + 1;
    file.set_len(length).unwrap();
    assert_eq!(
        read_measured_metadata(&mut file, length).unwrap().len() as u64,
        length
    );
    file.seek(SeekFrom::Start(0)).unwrap();
    assert!(read_measured_metadata(&mut file, length - 1).is_err());
    file.set_len(length - 1).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    assert!(read_measured_metadata(&mut file, length).is_err());
}

#[test]
fn object_growth_cannot_expand_the_accounted_read_allowance() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&[0; 16]).unwrap();
    let admitted = file.metadata().unwrap().len();
    file.write_all(&[1; 128]).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    let mut output = Vec::new();
    assert!(copy_exact_object(&mut file, &mut output, admitted, Instant::now() + WALL).is_err());
    assert_eq!(output.len(), admitted as usize);
    assert_eq!(file.stream_position().unwrap(), admitted + 1);
}

#[test]
fn growing_cache_file_reads_only_the_bounded_prefix() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&[0; 128]).unwrap();
    file.seek(SeekFrom::Start(0)).unwrap();
    assert!(
        read_cache_bytes(&mut file, 16)
            .unwrap_err()
            .to_string()
            .contains("byte bound")
    );
    assert_eq!(file.stream_position().unwrap(), 17);
}

#[test]
#[ignore = "isolated credential callback environment"]
fn credential_callback_helper() {
    let root = private_tempdir();
    let url = std::env::var("AIPERF_CACHE_TEST_AUTH_URL").unwrap();
    let result = run_git(
        root.path(),
        &["-c", "protocol.http.allow=always", "ls-remote", &url],
        None,
        Instant::now() + Duration::from_secs(10),
        None,
    )
    .unwrap();
    assert!(
        !result.status.success(),
        "401 must refuse without prompting"
    );
}

#[test]
fn unbound_git_commands_do_not_inherit_credential_callbacks() {
    use std::os::unix::fs::PermissionsExt;
    use std::{
        net::TcpListener,
        sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };
    let root = private_tempdir();
    let marker = root.path().join("prompted");
    let script = root.path().join("askpass");
    std::fs::write(
        &script,
        b"#!/bin/sh\nprintf prompted > \"$AIPERF_CACHE_TEST_ASKPASS_MARKER\"\nexit 1\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let requests = Arc::new(AtomicUsize::new(0));
    let server_stop = stop.clone();
    let server_requests = requests.clone();
    let server = std::thread::spawn(move || {
        while !server_stop.load(Ordering::Acquire) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .unwrap();
                    let mut request = [0; 4096];
                    let _ = stream.read(&mut request);
                    server_requests.fetch_add(1, Ordering::Relaxed);
                    let _ = stream.write_all(b"HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Basic realm=fixture\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    sleep(Duration::from_millis(5))
                }
                Err(error) => panic!("fixture server: {error}"),
            }
        }
    });
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::credential_callback_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
                "--nocapture",
            ])
            .env(
                "AIPERF_CACHE_TEST_AUTH_URL",
                format!("http://{address}/task.git"),
            )
            .env("GIT_ASKPASS", &script)
            .env("SSH_ASKPASS", &script)
            .env("AIPERF_CACHE_TEST_ASKPASS_MARKER", &marker)
            .env("NO_PROXY", "127.0.0.1")
            .env("no_proxy", "127.0.0.1"),
    );
    stop.store(true, Ordering::Release);
    server.join().unwrap();
    assert!(status.success());
    assert!(
        requests.load(Ordering::Relaxed) > 0,
        "the credential challenge must actually be observed"
    );
    assert!(
        !marker.exists(),
        "Git commands without fetch authority must not inherit credential callbacks"
    );
}

#[test]
#[ignore = "isolated cache environment"]
fn cache_environment_helper() {
    let actual = CacheOptions::from_env();
    if std::env::var("AIPERF_CACHE_TEST_ENV_ERROR").as_deref() == Ok("1") {
        assert!(actual.is_err());
    } else {
        assert_eq!(
            actual.unwrap().root,
            PathBuf::from(std::env::var_os("AIPERF_CACHE_TEST_EXPECTED_ROOT").unwrap())
        );
    }
}

#[test]
fn empty_relative_xdg_and_home_do_not_create_cwd_caches() {
    let root = private_tempdir();
    let home = root.path().join("home");
    let xdg = root.path().join("xdg");
    for (xdg_value, home_value, expected, has_error) in [
        (
            PathBuf::new(),
            home.clone(),
            home.join(".cache/aiperf/eval"),
            false,
        ),
        (
            PathBuf::from("relative"),
            home.clone(),
            home.join(".cache/aiperf/eval"),
            false,
        ),
        (xdg.clone(), home, xdg.join("aiperf/eval"), false),
        (PathBuf::new(), PathBuf::new(), PathBuf::new(), true),
        (
            PathBuf::new(),
            PathBuf::from("relative"),
            PathBuf::new(),
            true,
        ),
    ] {
        let status = run_exact_child(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    &format!(
                        "{}::cache_environment_helper",
                        module_path!().split_once("::").unwrap().1
                    ),
                    "--ignored",
                ])
                .env_remove("AIPERF_CACHE_DIR")
                .env("XDG_CACHE_HOME", xdg_value)
                .env("HOME", home_value)
                .env("AIPERF_CACHE_TEST_EXPECTED_ROOT", expected)
                .env(
                    "AIPERF_CACHE_TEST_ENV_ERROR",
                    if has_error { "1" } else { "0" },
                ),
        );
        assert!(status.success());
    }
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
}

#[test]
fn offline_cache_refusal_preserves_the_underlying_reason() {
    let (_source, url, revision) = fixture(true, ObjectFormat::Sha1);
    let root = private_tempdir();
    acquire(
        &url,
        &members(&revision),
        &options(root.path(), false),
        None,
    )
    .unwrap();
    std::fs::remove_file(cached(root.path(), &url).join("cache.json")).unwrap();
    let message = format!(
        "{:#}",
        acquire(&url, &members(&revision), &options(root.path(), true), None).unwrap_err()
    );
    assert!(message.contains("--offline") && message.contains("No such file"));
}

#[test]
fn live_object_accounting_tolerates_only_disappearing_fetch_entries() {
    let root = private_tempdir();
    let objects = root.path().join("objects");
    std::fs::create_dir(&objects).unwrap();
    let temporary = objects.join("tmp_pack");
    std::fs::write(&temporary, [0; 32]).unwrap();
    let entry = std::fs::read_dir(&objects)
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    std::fs::remove_file(temporary).unwrap();
    assert!(object_metadata(&entry, true).unwrap().is_none());
    assert!(object_metadata(&entry, false).is_err());
    assert_eq!(object_bytes(root.path(), false).unwrap(), 0);
    std::fs::remove_dir(objects).unwrap();
    assert_eq!(object_bytes(root.path(), true).unwrap(), 0);
    assert!(object_bytes(root.path(), false).is_err());
}

#[test]
fn stderr_observation_does_not_reposition_the_child_writer() {
    let file = tempfile::tempfile().unwrap();
    let mut writer = file.try_clone().unwrap();
    writer.write_all(b"first\n").unwrap();
    writer.seek(SeekFrom::Start(2)).unwrap();
    assert_eq!(read_at_bounded(&file, 100).unwrap(), b"first\n");
    assert_eq!(writer.stream_position().unwrap(), 2);
    writer.seek(SeekFrom::End(0)).unwrap();
    writer.write_all(b"second\n").unwrap();
    assert_eq!(read_at_bounded(&file, 100).unwrap(), b"first\nsecond\n");
}

#[test]
fn interrupted_atomic_exchange_keeps_the_new_canonical_cache() {
    let root = private_tempdir();
    let parent = open_root(root.path()).unwrap();
    child_directory(&parent, "live", true).unwrap();
    child_directory(&parent, "stage", true).unwrap();
    std::fs::write(root.path().join("live/value"), b"old").unwrap();
    std::fs::write(root.path().join("stage/value"), b"new").unwrap();
    let result = std::panic::catch_unwind(|| {
        atomic_exchange(&parent, OsStr::new("stage"), OsStr::new("live"), || {
            panic!("injected interruption after publication")
        })
        .unwrap();
    });
    assert!(result.is_err());
    assert_eq!(
        std::fs::read(root.path().join("live/value")).unwrap(),
        b"new"
    );
    assert_eq!(
        std::fs::read(root.path().join("stage/value")).unwrap(),
        b"old"
    );
}

#[test]
fn quarantine_count_bytes_and_symlink_custody_are_bounded() {
    let root = private_tempdir();
    let parent = open_root(root.path()).unwrap();
    let foreign = private_tempdir();
    std::fs::write(foreign.path().join("kept"), b"outside").unwrap();
    for index in 0..4 {
        let name = format!(".quarantine-test-{index}");
        let directory = child_directory(&parent, &name, true).unwrap();
        std::fs::write(fd_path(&directory).unwrap().join("payload"), [0; 20]).unwrap();
        std::os::unix::fs::symlink(
            foreign.path(),
            fd_path(&directory).unwrap().join("external"),
        )
        .unwrap();
    }
    prune_quarantines(&parent, ".quarantine-test-", 2, 1, Instant::now() + WALL).unwrap();
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    assert_eq!(
        std::fs::read(foreign.path().join("kept")).unwrap(),
        b"outside"
    );
    for index in 0..4 {
        child_directory(&parent, format!(".quarantine-test-{index}"), true).unwrap();
    }
    prune_quarantines(&parent, ".quarantine-test-", 2, 1000, Instant::now() + WALL).unwrap();
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 2);
    assert!(!root.path().join(".quarantine-test-0").exists());
    assert!(!root.path().join(".quarantine-test-1").exists());
}

#[test]
fn repair_publication_accepts_owned_poisoned_quarantine_modes() {
    use std::os::unix::fs::PermissionsExt;
    let root = private_tempdir();
    let parent = open_root(root.path()).unwrap();
    let source = fresh_repository(ObjectFormat::Sha1, Instant::now() + WALL).unwrap();
    let receipt = SourceCacheReceipt::default();
    publish(
        &parent,
        "live.git",
        source.path(),
        ObjectFormat::Sha1,
        &receipt,
        false,
        Instant::now() + WALL,
    )
    .unwrap();
    std::fs::set_permissions(
        root.path().join("live.git/objects"),
        std::fs::Permissions::from_mode(0o777),
    )
    .unwrap();
    publish(
        &parent,
        "live.git",
        source.path(),
        ObjectFormat::Sha1,
        &receipt,
        true,
        Instant::now() + WALL,
    )
    .unwrap();
    assert_eq!(
        std::fs::metadata(root.path().join("live.git/objects"))
            .unwrap()
            .mode()
            & 0o777,
        0o700
    );
    publish(
        &parent,
        "live.git",
        source.path(),
        ObjectFormat::Sha1,
        &receipt,
        true,
        Instant::now() + WALL,
    )
    .unwrap();
    assert!(root.path().join("live.git/cache.json").is_file());
}

#[test]
fn publication_traversals_refuse_expired_deadlines() {
    let root = private_tempdir();
    std::fs::write(root.path().join("object"), b"kept").unwrap();
    let expired = Instant::now();
    assert!(
        private_object_modes(root.path(), expired)
            .unwrap_err()
            .to_string()
            .contains("wall-time")
    );
    assert!(
        sync_tree(root.path(), expired)
            .unwrap_err()
            .to_string()
            .contains("wall-time")
    );
    private_object_modes(root.path(), Instant::now() + WALL).unwrap();
    sync_tree(root.path(), Instant::now() + WALL).unwrap();
}

#[test]
fn publication_sync_refuses_expiry_during_last_filesystem_call() {
    for with_object in [false, true] {
        let root = private_tempdir();
        if with_object {
            std::fs::write(root.path().join("object"), b"kept").unwrap();
        }
        let deadline = Instant::now() + Duration::from_millis(100);
        let called = std::cell::Cell::new(false);
        let result = sync_tree_with(root.path(), deadline, &|file| {
            called.set(true);
            file.sync_all()?;
            sleep(deadline.saturating_duration_since(Instant::now()) + Duration::from_millis(1));
            Ok(())
        });
        assert!(called.get());
        assert!(result.unwrap_err().to_string().contains("wall-time"));
    }
}

#[test]
fn deadline_refuses_before_launch() {
    let root = private_tempdir();
    assert!(
        run_git(root.path(), &["version"], None, Instant::now(), None)
            .unwrap_err()
            .to_string()
            .contains("wall-time")
    );
}

#[test]
#[ignore = "isolated subprocess environment for helper cleanup proof"]
fn descendant_cleanup_helper() {
    let root = private_tempdir();
    run_git(root.path(), &["version"], None, Instant::now() + WALL, None).unwrap();
}

// The proof reads the helper's procfs state; a zombie is reaped too
// late for a portable `kill(pid, 0)` probe to distinguish it.
#[cfg(target_os = "linux")]
#[test]
fn exited_git_leader_cannot_leave_a_helper_running() {
    use std::os::unix::fs::PermissionsExt;
    let root = private_tempdir();
    let script = root.path().join("git-helper");
    let pid_file = root.path().join("helper-pid");
    std::fs::write(
        &script,
        b"#!/bin/sh\nsleep 30 &\nprintf '%s' \"$!\" > \"$AIPERF_CACHE_TEST_PID\"\nexit 0\n",
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700)).unwrap();
    let status = run_exact_child(
        Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!(
                    "{}::descendant_cleanup_helper",
                    module_path!().split_once("::").unwrap().1
                ),
                "--ignored",
            ])
            .env("AIPERF_CACHE_TEST_GIT", &script)
            .env("AIPERF_CACHE_TEST_PID", &pid_file),
    );
    assert!(status.success());
    let pid = std::fs::read_to_string(pid_file).unwrap();
    println!("cache-proof helper_pid={pid}");
    let path = PathBuf::from(format!("/proc/{pid}/status"));
    let deadline = Instant::now() + Duration::from_secs(5);
    while let Ok(status) = std::fs::read_to_string(&path) {
        if status
            .lines()
            .any(|line| line.starts_with("State:") && line.contains('Z'))
        {
            break;
        }
        check_deadline(deadline).expect("Git helper must be killed even after leader success");
        sleep(Duration::from_millis(10));
    }
}

#[test]
#[ignore = "subprocess helper for flock proof"]
fn lock_process_helper() {
    let root = PathBuf::from(std::env::var_os("AIPERF_CACHE_LOCK_HELPER").unwrap());
    let directory = open_root(&root).unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    let _lock = lock_url(&directory, "test.lock", deadline).unwrap();
    if std::env::var_os("AIPERF_CACHE_LOCK_BLOCKED").is_some() {
        std::fs::write(root.join("acquired"), b"locked").unwrap();
    } else {
        std::fs::write(root.join("held"), b"locked").unwrap();
        while !root.join("release").exists() {
            check_deadline(deadline).unwrap();
            sleep(Duration::from_millis(5));
        }
    }
}

#[test]
fn two_processes_are_serialized_by_flock() {
    let root = private_tempdir();
    let helper = format!(
        "{}::lock_process_helper",
        module_path!().split_once("::").unwrap().1
    );
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &helper, "--ignored"])
        .env("AIPERF_CACHE_LOCK_HELPER", root.path())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !root.path().join("held").exists() {
        assert!(
            child.try_wait().unwrap().is_none(),
            "helper exited before obtaining flock"
        );
        check_deadline(deadline).unwrap();
        sleep(Duration::from_millis(5));
    }
    let mut waiter = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &helper, "--ignored"])
        .env("AIPERF_CACHE_LOCK_HELPER", root.path())
        .env("AIPERF_CACHE_LOCK_BLOCKED", root.path().join("blocked"))
        .spawn()
        .unwrap();
    while !root.path().join("blocked").exists() && !root.path().join("acquired").exists() {
        check_deadline(deadline).unwrap();
        assert!(
            waiter.try_wait().unwrap().is_none(),
            "waiter exited without a lock result"
        );
        sleep(Duration::from_millis(5));
    }
    let blocked = !root.path().join("acquired").exists();
    std::fs::write(root.path().join("release"), b"release").unwrap();
    assert!(child.wait().unwrap().success());
    assert!(waiter.wait().unwrap().success());
    assert!(
        blocked,
        "the waiter must block while the holder retains the URL flock"
    );
}

/// Run an exact-filtered child of this test binary and require that it ran.
///
/// libtest exits 0 when an `--exact` name matches nothing, so a successful
/// status alone does not prove the helper executed. Stdout goes to a file,
/// not a pipe, so a descendant that outlives the child cannot stall the parent.
fn run_exact_child(command: &mut Command) -> std::process::ExitStatus {
    use std::io::{Read as _, Seek as _};
    let mut stdout = tempfile::tempfile().unwrap();
    let status = command
        .stdout(stdout.try_clone().unwrap())
        .status()
        .unwrap();
    let mut text = String::new();
    stdout.rewind().unwrap();
    stdout.read_to_string(&mut text).unwrap();
    print!("{text}");
    if status.success() {
        assert!(
            text.contains("1 passed"),
            "the exact-filtered child must run exactly one test, not zero: {text}"
        );
    }
    status
}
