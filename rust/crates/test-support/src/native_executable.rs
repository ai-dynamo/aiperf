// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Test-only resolver for an invocation-owned native executable lease.
//! Bare Cargo remains usable but unpinned. A declared lease never falls back to
//! Cargo's mutable path. The external owner hashes before/after the complete
//! chain and reaps descendants before cleanup; this module does not own bytes.

use std::fs::{self, OpenOptions};
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use serde::Deserialize;

const LEASE_ENV: &str = "AIPERF_TEST_EXECUTABLE_LEASE";
const TOKEN_ENV: &str = "AIPERF_TEST_EXECUTABLE_TOKEN";
const MAX_MANIFEST_BYTES: u64 = 65_536;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Identity {
    dev: u64,
    ino: u64,
    size: u64,
    mtime_ns: u64,
    ctime_ns: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Owner {
    pid: u32,
    start_ticks: u64,
    boot_id: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LockIdentity {
    dev: u64,
    ino: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Lease {
    version: u32,
    token: String,
    owner: Owner,
    lock_identity: LockIdentity,
    producer: serde_json::Value,
    source: String,
    snapshot: String,
    source_identity: Identity,
    snapshot_identity: Identity,
    sha256: String,
    copy_method: String,
    creation_seconds: f64,
}

fn resolve(cargo_binary: &str) -> Result<String, String> {
    let lease_path = std::env::var_os(LEASE_ENV);
    let token = std::env::var_os(TOKEN_ENV);
    match (lease_path, token) {
        (None, None) => {
            if !Path::new(cargo_binary).is_file() {
                return Err("unwrapped Cargo executable is unavailable".into());
            }
            Ok(cargo_binary.to_owned())
        }
        (Some(lease_path), Some(token)) => {
            let mut options = OpenOptions::new();
            options.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
            }
            let file = options
                .open(&lease_path)
                .map_err(|error| error.to_string())?;
            let metadata = file.metadata().map_err(|error| error.to_string())?;
            if !metadata.is_file() || metadata.len() == 0 || metadata.len() > MAX_MANIFEST_BYTES {
                return Err("lease must be a bounded nonempty regular file".into());
            }
            let mut bytes = Vec::new();
            file.take(MAX_MANIFEST_BYTES + 1)
                .read_to_end(&mut bytes)
                .map_err(|error| error.to_string())?;
            if bytes.len() as u64 > MAX_MANIFEST_BYTES {
                return Err("lease exceeded bound during read".into());
            }
            let lease: Lease = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
            if lease.version != 2 || token.to_str() != Some(lease.token.as_str()) {
                return Err("invalid lease version or owner token".into());
            }
            if Path::new(&lease.source) != Path::new(cargo_binary)
                || !Path::new(&lease.snapshot).is_absolute()
                || lease.snapshot == lease.source
                || Path::new(&lease.snapshot).parent() != Path::new(&lease_path).parent()
                || !matches!(lease.copy_method.as_str(), "reflink" | "streamed")
                || !lease.creation_seconds.is_finite()
                || lease.creation_seconds < 0.0
                || lease.sha256.len() != 64
                || !lease.sha256.bytes().all(|value| value.is_ascii_hexdigit())
                || !lease.producer.is_object()
                || lease
                    .producer
                    .get("freshness_claim")
                    .and_then(|v| v.as_str())
                    != Some("none; source-build freshness requires its own proof")
                || !matches!(
                    lease.producer.get("kind").and_then(|v| v.as_str()),
                    Some("cargo-test-artifact" | "explicit-source")
                )
            {
                return Err("lease does not bind this Cargo artifact and private snapshot".into());
            }
            let metadata =
                fs::symlink_metadata(&lease.snapshot).map_err(|error| error.to_string())?;
            if !metadata.is_file()
                || !metadata.permissions().readonly()
                || metadata.len() != lease.snapshot_identity.size
                || metadata.len() != lease.source_identity.size
                || metadata.len() == 0
                || metadata.len() > 8 * 1024 * 1024 * 1024
                || (lease.snapshot_identity.dev, lease.snapshot_identity.ino)
                    == (lease.source_identity.dev, lease.source_identity.ino)
            {
                return Err("snapshot metadata does not match bound executable".into());
            }
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                let bound = &lease.snapshot_identity;
                if metadata.dev() != bound.dev
                    || metadata.ino() != bound.ino
                    || i128::from(metadata.mtime()) * 1_000_000_000
                        + i128::from(metadata.mtime_nsec())
                        != i128::from(bound.mtime_ns)
                    || i128::from(metadata.ctime()) * 1_000_000_000
                        + i128::from(metadata.ctime_nsec())
                        != i128::from(bound.ctime_ns)
                    || (bound.dev, bound.ino)
                        == (lease.source_identity.dev, lease.source_identity.ino)
                {
                    return Err("snapshot identity differs from independent bound inode".into());
                }
                if metadata.mode() & 0o111 == 0 {
                    return Err("bound snapshot is not executable".into());
                }
            }
            #[cfg(target_os = "linux")]
            {
                use std::os::unix::fs::MetadataExt;
                let pid = lease.owner.pid;
                if pid == 0 || lease.owner.start_ticks == 0 {
                    return Err("invalid executable lifetime owner".into());
                }
                let stat = fs::read_to_string(format!("/proc/{pid}/stat"))
                    .map_err(|error| error.to_string())?;
                let start_ticks = stat
                    .rsplit_once(')')
                    .and_then(|(_, fields)| fields.split_whitespace().nth(19))
                    .and_then(|ticks| ticks.parse::<u64>().ok());
                let boot = fs::read_to_string("/proc/sys/kernel/random/boot_id")
                    .map_err(|error| error.to_string())?;
                if start_ticks != Some(lease.owner.start_ticks)
                    || boot.trim() != lease.owner.boot_id
                {
                    return Err("executable owner process identity differs".into());
                }
                let directory = Path::new(&lease_path)
                    .parent()
                    .ok_or("executable lease lacks private directory")?;
                let parent = fs::symlink_metadata(directory).map_err(|error| error.to_string())?;
                // SAFETY: geteuid has no arguments or memory preconditions.
                if !parent.is_dir()
                    || parent.mode() & 0o077 != 0
                    || parent.uid() != unsafe { libc::geteuid() }
                {
                    return Err("executable lease directory is not owner-private".into());
                }
                let lock = options
                    .open(directory.join("owner.lock"))
                    .map_err(|error| error.to_string())?;
                let locked = lock.metadata().map_err(|error| error.to_string())?;
                if !locked.is_file()
                    || locked.dev() != lease.lock_identity.dev
                    || locked.ino() != lease.lock_identity.ino
                {
                    return Err("executable owner lock identity differs".into());
                }
                use std::os::fd::AsRawFd;
                // SAFETY: a valid owned descriptor; nonblocking probe only. A free
                // lock is invalid even if a PID with the same number exists.
                if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
                    return Err("executable lifetime owner lock is not held".into());
                }
                if std::io::Error::last_os_error().raw_os_error() != Some(libc::EWOULDBLOCK) {
                    return Err("executable lifetime owner lock could not be verified".into());
                }
            }
            #[cfg(not(target_os = "linux"))]
            {
                let _ = (
                    lease.owner.pid,
                    lease.owner.start_ticks,
                    lease.owner.boot_id,
                    lease.lock_identity.dev,
                    lease.lock_identity.ino,
                    // Strictly deserialize the same lease schema on all platforms,
                    // even though Unix-only identity comparison uses these fields.
                    lease.source_identity.mtime_ns,
                    lease.source_identity.ctime_ns,
                    lease.snapshot_identity.mtime_ns,
                    lease.snapshot_identity.ctime_ns,
                );
                Err("declared executable leases currently require Linux ownership proof".into())
            }
            #[cfg(target_os = "linux")]
            Ok(lease.snapshot)
        }
        _ => Err("incomplete executable lease declaration".into()),
    }
}

/// Resolve one pathname per test process; declared invalid leases fail closed.
pub fn binary(cargo_binary: &str) -> &'static str {
    static BINARY: OnceLock<String> = OnceLock::new();
    BINARY.get_or_init(|| {
        resolve(cargo_binary).unwrap_or_else(|error| panic!("native executable lease: {error}"))
    })
}
