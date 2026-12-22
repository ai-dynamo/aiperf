// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fresh-process lease rejection and stable independent-path pins.

#[cfg(target_os = "linux")]
use crate::native_executable;

#[cfg(target_os = "linux")]
#[test]
fn declared_lease_is_bound_and_invalid_lease_never_falls_back() {
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::process::{Command, Stdio};
    use std::time::Duration;

    use wait_timeout::ChildExt;
    const CHILD: &str = "AIPERF_TEST_EXECUTABLE_RESOLVER_CHILD";
    if let Ok(expected) = std::env::var(CHILD) {
        let resolved = native_executable::binary(env!("CARGO_BIN_EXE_aiperf"));
        assert_eq!(resolved, expected);
        assert_eq!(
            resolved,
            native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
        );
        for thread in (0..8)
            .map(|_| std::thread::spawn(|| native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))))
            .collect::<Vec<_>>()
        {
            assert_eq!(thread.join().unwrap(), resolved);
        }
        return;
    }
    let directory = tempfile::tempdir().expect("create lease fixture");
    fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o700)).unwrap();
    let binary = directory.path().join("aiperf");
    fs::write(&binary, b"independent test executable bytes").expect("write fixture executable");
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o555)).unwrap();
    let metadata = fs::metadata(&binary).unwrap();
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(true)
        .open(directory.path().join("owner.lock"))
        .unwrap();
    let lock_metadata = lock.metadata().unwrap();
    // SAFETY: an owned valid descriptor and a nonblocking flock operation.
    assert_eq!(
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    let owner_stat = fs::read_to_string(format!("/proc/{}/stat", std::process::id())).unwrap();
    let start_ticks = owner_stat
        .rsplit_once(')')
        .unwrap()
        .1
        .split_whitespace()
        .nth(19)
        .unwrap()
        .parse::<u64>()
        .unwrap();
    let boot_id = fs::read_to_string("/proc/sys/kernel/random/boot_id").unwrap();
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        serde_json::json!({
            "dev": metadata.dev(), "ino": metadata.ino(), "size": metadata.len(),
            "mtime_ns": metadata.mtime() * 1_000_000_000 + metadata.mtime_nsec(),
            "ctime_ns": metadata.ctime() * 1_000_000_000 + metadata.ctime_nsec(),
        })
    };
    #[cfg(not(unix))]
    let identity = serde_json::json!({
        "dev": 0, "ino": 1, "size": metadata.len(), "mtime_ns": 0, "ctime_ns": 0,
    });
    let mut source_identity = identity.clone();
    source_identity["ino"] = serde_json::json!(0);
    let manifest = serde_json::json!({
        "version": 2, "token": "test-owner-token",
        "owner": { "pid": std::process::id(), "start_ticks": start_ticks, "boot_id": boot_id.trim() },
        "lock_identity": { "dev": lock_metadata.dev(), "ino": lock_metadata.ino() },
        "producer": { "kind": "explicit-source", "freshness_claim": "none; source-build freshness requires its own proof" },
        "source": env!("CARGO_BIN_EXE_aiperf"), "snapshot": binary,
        "source_identity": source_identity, "snapshot_identity": identity,
        "sha256": "0".repeat(64), "copy_method": "streamed", "creation_seconds": 0.0,
    });
    let lease = directory.path().join("lease.json");
    for (index, variant) in [
        "valid",
        "wrong-token",
        "bad-version",
        "missing-lease",
        "partial",
        "wrong-source",
        "wrong-inode",
        "wrong-owner-start",
        "wrong-owner-boot",
        "unlocked-owner",
        "wrong-lock-inode",
        "missing-producer",
        "nonprivate-directory",
    ]
    .into_iter()
    .enumerate()
    {
        fs::set_permissions(
            directory.path(),
            fs::Permissions::from_mode(if variant == "nonprivate-directory" {
                0o755
            } else {
                0o700
            }),
        )
        .unwrap();
        let mut record = manifest.clone();
        if variant == "bad-version" {
            record["version"] = serde_json::json!(1);
        }
        if variant == "wrong-source" {
            record["source"] = serde_json::json!("/unrelated/Cargo/artifact");
        }
        if variant == "wrong-inode" {
            record["snapshot_identity"]["ino"] = serde_json::json!(0);
        }
        if variant == "wrong-owner-start" {
            record["owner"]["start_ticks"] = serde_json::json!(start_ticks + 1);
        }
        if variant == "wrong-owner-boot" {
            record["owner"]["boot_id"] = serde_json::json!("different-boot");
        }
        if variant == "wrong-lock-inode" {
            record["lock_identity"]["ino"] = serde_json::json!(0);
        }
        if variant == "missing-producer" {
            record.as_object_mut().unwrap().remove("producer");
        }
        // SAFETY: an owned descriptor; each row explicitly selects lock custody.
        assert_eq!(
            unsafe {
                libc::flock(
                    lock.as_raw_fd(),
                    if variant == "unlocked-owner" {
                        libc::LOCK_UN
                    } else {
                        libc::LOCK_EX | libc::LOCK_NB
                    },
                )
            },
            0
        );
        fs::write(&lease, serde_json::to_vec(&record).unwrap()).unwrap();
        if variant == "missing-lease" {
            fs::remove_file(&lease).unwrap();
        }
        let stdout = directory.path().join(format!("stdout-{index}"));
        let stderr = directory.path().join(format!("stderr-{index}"));
        let mut command = Command::new(std::env::current_exe().unwrap());
        command
            .args([
                &format!(
                    "{}::declared_lease_is_bound_and_invalid_lease_never_falls_back",
                    module_path!().split_once("::").unwrap().1
                ),
                "--exact",
                "--nocapture",
            ])
            .env(CHILD, &binary)
            .env("AIPERF_TEST_EXECUTABLE_LEASE", &lease)
            .env(
                "AIPERF_TEST_EXECUTABLE_TOKEN",
                if variant == "wrong-token" {
                    "different"
                } else {
                    "test-owner-token"
                },
            )
            .stdout(Stdio::from(fs::File::create(&stdout).unwrap()))
            .stderr(Stdio::from(fs::File::create(&stderr).unwrap()));
        if variant == "partial" {
            command.env_remove("AIPERF_TEST_EXECUTABLE_TOKEN");
        }
        let mut child = command.spawn().unwrap();
        let status = child.wait_timeout(Duration::from_secs(10)).unwrap();
        if status.is_none() {
            child.kill().unwrap();
            child.wait().unwrap();
        }
        let output = fs::read_to_string(&stdout).unwrap() + &fs::read_to_string(&stderr).unwrap();
        assert!(status.is_some(), "lease child deadline: {output}");
        assert_eq!(
            status.unwrap().success(),
            variant == "valid",
            "{variant}: {output}"
        );
        if variant == "valid" {
            assert!(
                output.contains("1 passed; 0 failed"),
                "positive child result: {output}"
            );
        } else {
            assert!(
                output.contains("native executable lease:"),
                "fail-closed child diagnostic: {output}"
            );
        }
    }
    // Windows requires removal of the readonly bit even for this owned fixture.
    let mut permissions = fs::metadata(&binary).unwrap().permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        permissions.set_mode(0o600);
    }
    #[cfg(not(unix))]
    permissions.set_readonly(false);
    fs::set_permissions(&binary, permissions).unwrap();
}
