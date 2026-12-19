// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scratch directories for fsync-heavy tests.
//!
//! Durability-path tests fsync every journal record, ledger line and bundle
//! file. On a shared host whose system tempdir is one contended disk, device
//! flush latency — not any clock — dominates the suite: a pass that costs
//! milliseconds solo stretches to tens of seconds once every lane fsyncs the
//! same filesystem. Placing scratch on tmpfs keeps the identical
//! write-then-fsync call pattern (fsync still runs; it is a tmpfs no-op)
//! while removing the device wait, so the tests keep exercising the real
//! durability path.
//!
//! Falls back to the system tempdir where no tmpfs is mounted or it cannot
//! hold the directory (macOS, Windows, an absent or full `/dev/shm`).
//!
//! Contract: small scratch only — KiB-scale files, low-MiB totals per test.
//! The fallback is chosen when the directory is created; the helper neither
//! measures nor reserves capacity, so a later large write can still overflow
//! a small shm (some pods cap `/dev/shm` at 64 MiB). A test that writes tens
//! of MiB or more — the stream-past-bound fixtures' 64 MiB payloads, or the
//! 16 MiB published lock in eval-scheduler's
//! `config_path_run_publishes_eval_yaml_and_large_dataset_lock` — must use
//! the system tempdir directly instead of this helper.
//!
//! On Linux, the first use in each process reaps scratch older than one hour
//! only when its tagged PID is absent from this user/PID namespace. A live or
//! reused PID always wins over age. Unknown ownership (including pre-tagging
//! directories), foreign namespaces, symlinks and uncertain liveness are left
//! alone. Normal cleanup still uses `TempDir` drop; this sweep recovers from
//! individual process SIGKILL, OOM and abort within a surviving PID namespace.
//! There is one scan per process (also one per test under process-per-test runners),
//! not per call. Residue from destroyed namespaces cannot be safely attributed
//! by this liveness check and is deliberately retained.
//!
//! Two limits are worth knowing before relying on this helper:
//!
//! - **Do not detach scratch from its owner.** The liveness check looks only at
//!   the tagged PID, so a directory whose owner died but which a *live* process
//!   is still using — a forked child that outlives its parent, or anything
//!   holding it as its working directory — is reaped once it is an hour old.
//!   `TempDir::keep()` and `into_path()` hand a directory past its owner's
//!   lifetime and must not be used with this helper.
//! - **`/proc` visibility is assumed.** Only `NotFound` proves absence, so a
//!   permission error preserves scratch; but a live owner that `/proc` hides
//!   from us entirely (a non-dumpable process under `hidepid=2`) would read as
//!   absent. Docker's default `hidepid=0` is unaffected, and nothing in the
//!   workspace makes a test process non-dumpable.

/// A fresh temporary directory on the fastest local filesystem available.
pub fn tempdir() -> tempfile::TempDir {
    #[cfg(unix)]
    {
        #[cfg(target_os = "linux")]
        let prefix = linux::prefix();
        #[cfg(not(target_os = "linux"))]
        let prefix = "aiperf-scratch-";
        if let Ok(dir) = tempfile::Builder::new()
            .prefix(prefix)
            .tempdir_in("/dev/shm")
        {
            return dir;
        }
    }
    tempfile::tempdir().expect("tempdir")
}

// /proc provides a no-signal liveness check without adding dependencies to every
// crate that includes this test-support module. Other platforms keep the fallback.
#[cfg(target_os = "linux")]
mod linux {
    use std::fs;
    use std::os::unix::fs::MetadataExt;
    use std::path::Path;
    use std::sync::OnceLock;
    use std::time::{Duration, SystemTime};

    const ROOT: &str = "/dev/shm";
    // A grace period, not a substitute for liveness: even a week-old directory
    // survives while its PID exists. PID reuse can delay collection, never grant
    // permission to delete a live process's scratch. One hour avoids churn around
    // short-lived tests/startup and bounds crash residue to the next process's
    // first use after the grace period. There is no timer or per-call sweep.
    const MIN_AGE: Duration = Duration::from_secs(60 * 60);

    pub(super) fn prefix() -> &'static str {
        static PREFIX: OnceLock<String> = OnceLock::new();
        PREFIX.get_or_init(|| {
            let Some(scope) = scope() else {
                // Unknown proc/PID namespace: allocation is fine, deletion isn't.
                return format!("aiperf-scratch-{}-", std::process::id());
            };
            reap(Path::new(ROOT), &scope, SystemTime::now());
            format!("{scope}{}-", std::process::id())
        })
    }

    fn scope() -> Option<String> {
        // A shared mount need not imply a shared PID namespace. Only collect
        // names from this namespace and user, and verify proc sees our PID.
        let pid = std::process::id().to_string();
        if fs::read_link("/proc/self").ok()?.to_str()? != pid {
            return None;
        }
        let namespace = fs::metadata("/proc/self/ns/pid").ok()?.ino();
        let uid = filesystem_uid()?;
        Some(format!("aiperf-scratch-v1-{namespace}-{uid}-"))
    }

    fn filesystem_uid() -> Option<u32> {
        // /proc/self's inode owner can become root for non-dumpable processes.
        // The fourth Uid field is the fsuid used for directory creation instead.
        fs::read_to_string("/proc/self/status")
            .ok()?
            .lines()
            .find_map(|line| line.strip_prefix("Uid:"))?
            .split_whitespace()
            .nth(3)?
            .parse()
            .ok()
    }

    fn reap(root: &Path, scope: &str, now: SystemTime) {
        let Ok(entries) = fs::read_dir(root) else {
            return;
        };
        let Some(uid) = filesystem_uid() else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some((pid, suffix)) = name
                .to_str()
                .and_then(|name| name.strip_prefix(scope))
                .and_then(|name| name.split_once('-'))
            else {
                continue;
            };
            let Ok(parsed) = pid.parse::<u32>() else {
                continue;
            };
            // `u32::from_str` accepts non-canonical forms (`+318849`, `000318849`).
            // The helper never emits those, so a name that does not round-trip is
            // not ours to attribute — and reaping it would mean deleting a
            // directory whose owner tag we did not actually read.
            if parsed.to_string() != pid {
                continue;
            }
            if parsed == 0 || suffix.is_empty() {
                continue;
            }
            let path = entry.path();
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            if !metadata.is_dir() || metadata.uid() != uid {
                continue;
            }
            let age = metadata
                .modified()
                .ok()
                .and_then(|time| now.duration_since(time).ok());
            if !age.is_some_and(|age| age >= MIN_AGE) {
                continue;
            }
            // Only NotFound proves absence. Permission failures and all other
            // uncertainty preserve scratch. Reused PIDs (including unrelated
            // processes and zombies) preserve it too, regardless of age.
            if fs::metadata(format!("/proc/{pid}"))
                .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
            {
                let _ = fs::remove_dir_all(path);
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        fn dead_pid() -> u32 {
            let mut child = std::process::Command::new("sh")
                .args(["-c", "exit 0"])
                .spawn()
                .expect("spawn owner");
            let pid = child.id();
            assert!(child.wait().expect("reap owner").success());
            assert!(!Path::new(&format!("/proc/{pid}")).exists());
            pid
        }

        fn fixture(root: &Path, scope: &str, pid: u32, age: Duration) -> tempfile::TempDir {
            let dir = tempfile::Builder::new()
                .prefix(&format!("{scope}{pid}-"))
                .tempdir_in(root)
                .expect("scratch fixture");
            fs::write(dir.path().join("payload"), b"small scratch").expect("write payload");
            fs::File::open(dir.path())
                .expect("open directory")
                .set_times(fs::FileTimes::new().set_modified(SystemTime::now() - age))
                .expect("age directory");
            dir
        }

        #[test]
        fn reaps_dead_owner_but_preserves_live_and_young_owners() {
            let root = tempfile::tempdir().expect("root");
            let scope = scope().expect("proc namespace");
            let dead = dead_pid();
            let old = MIN_AGE + Duration::from_secs(60);
            let stale = fixture(root.path(), &scope, dead, old);
            let live = fixture(root.path(), &scope, std::process::id(), old);
            let young = fixture(root.path(), &scope, dead, Duration::ZERO);
            reap(root.path(), &scope, SystemTime::now());
            assert!(
                !stale.path().exists(),
                "dead owner's old scratch must be reaped"
            );
            assert!(
                live.path().join("payload").exists(),
                "live owner must survive"
            );
            assert!(
                young.path().join("payload").exists(),
                "young scratch must survive"
            );
        }

        #[test]
        fn preserves_unattributed_foreign_namespace_and_symlink_entries() {
            let root = tempfile::tempdir().expect("root");
            let scope = scope().expect("proc namespace");
            let dead = dead_pid();
            let old = MIN_AGE + Duration::from_secs(60);
            let unattributed = fixture(root.path(), "aiperf-scratch-", dead, old);
            let foreign_scope = format!(
                "aiperf-scratch-v1-{}-{}-",
                u64::MAX,
                filesystem_uid().expect("fsuid")
            );
            let foreign = fixture(root.path(), &foreign_scope, dead, old);
            let target = fixture(root.path(), "unrelated-", dead, old);
            let link = root.path().join(format!("{scope}{dead}-link"));
            let file = root.path().join(format!("{scope}{dead}-file"));
            fs::write(&file, b"not a scratch directory").expect("regular file");
            std::os::unix::fs::symlink(target.path(), &link).expect("symlink");
            // Make even the link old enough: its preservation must not be an
            // accidental consequence of the age gate.
            reap(root.path(), &scope, SystemTime::now() + MIN_AGE * 2);
            assert!(unattributed.path().join("payload").exists());
            assert!(foreign.path().join("payload").exists());
            assert!(target.path().join("payload").exists());
            assert_eq!(
                fs::read(file).expect("regular file retained"),
                b"not a scratch directory"
            );
            assert!(
                fs::symlink_metadata(link)
                    .expect("link retained")
                    .is_symlink()
            );
        }

        #[test]
        fn preserves_non_canonical_pid_tags() {
            // `u32::from_str` accepts `+318849` and `000318849`; the helper never
            // emits either. A directory whose tag does not round-trip is not ours
            // to attribute, so it must survive even with a dead owner and an age
            // past the grace period.
            //
            // The suffix is load-bearing: `reap` splits the name on the first `-`
            // after the scope, so a name with no suffix is skipped before the
            // parse is ever reached and the test would pass with the canonical
            // check deleted. Keep a real suffix on both fixtures.
            let root = tempfile::tempdir().expect("root");
            let scope = scope().expect("proc namespace");
            let dead = dead_pid();
            let old = MIN_AGE + Duration::from_secs(60);
            let plus = fixture(root.path(), &scope, dead, old);
            let zeros = fixture(root.path(), &scope, dead, old);
            let canonical = format!("{dead}");
            let plus_path = root.path().join(format!("{scope}+{canonical}-keep"));
            let zeros_path = root.path().join(format!("{scope}000{canonical}-keep"));
            fs::rename(plus.path(), &plus_path).expect("rename to plus form");
            fs::rename(zeros.path(), &zeros_path).expect("rename to zero-padded form");
            for path in [&plus_path, &zeros_path] {
                fs::File::open(path)
                    .expect("open directory")
                    .set_times(fs::FileTimes::new().set_modified(SystemTime::now() - old))
                    .expect("age directory");
            }
            reap(root.path(), &scope, SystemTime::now());
            // Report both cases in one failure: a Rust test panics at the first
            // failing assertion, so two sequential asserts would prove only the
            // `+` form and leave the zero-padded form unobserved.
            let reaped: Vec<&str> = [("`+`-prefixed", &plus_path), ("zero-padded", &zeros_path)]
                .into_iter()
                .filter(|(_, path)| !path.join("payload").exists())
                .map(|(label, _)| label)
                .collect();
            assert!(
                reaped.is_empty(),
                "non-canonical PID tags must not be attributed, but these were reaped: {reaped:?}"
            );
        }

        #[test]
        #[ignore = "explicit shared-tmpfs demonstration; run alone in a fresh process"]
        fn reaper_pod_demonstration() {
            let scope = scope().expect("proc namespace");
            let dead = dead_pid();
            let old = MIN_AGE + Duration::from_secs(60);
            let stale = fixture(Path::new(ROOT), &scope, dead, old);
            let live = fixture(Path::new(ROOT), &scope, std::process::id(), old);
            let young = fixture(Path::new(ROOT), &scope, dead, Duration::ZERO);
            let allocated = super::super::tempdir();
            assert_eq!(allocated.path().parent(), Some(Path::new(ROOT)));
            assert!(
                allocated
                    .path()
                    .file_name()
                    .expect("name")
                    .to_str()
                    .expect("utf8")
                    .starts_with(&format!("{scope}{}-", std::process::id()))
            );
            println!("helper allocated: {}", allocated.path().display());
            println!("dead old exists: {}", stale.path().exists());
            println!("live old exists: {}", live.path().exists());
            println!("dead young exists: {}", young.path().exists());
            assert!(!stale.path().exists());
            assert!(live.path().join("payload").exists());
            assert!(young.path().join("payload").exists());
            let after_init = fixture(Path::new(ROOT), &scope, dead, old);
            let _second = super::super::tempdir();
            assert!(
                after_init.path().exists(),
                "must not sweep twice in one process"
            );
            println!(
                "dead old created after init exists: {}",
                after_init.path().exists()
            );
        }
    }
}
