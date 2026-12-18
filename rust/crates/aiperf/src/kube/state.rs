// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Durable, per-user Kubernetes target handoff.
//!
//! This record is deliberately small and untrusted on read: it is a convenience
//! for addressing commands, never an authorization source.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use aiperf_core::env::read_raw_os;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

const MAX_RECORD_BYTES: u64 = 8 * 1024;

/// Documentation entry for the `AIPERF_LAST_KUBE_BENCHMARK_PATH` singleton
/// read. Native-only test-isolation plumbing with no python/main equivalent
/// (the oracle hard-codes `~/.aiperf/last_kube_benchmark.json` with no
/// override). Read via [`read_raw_os`], so a non-Unicode value passes
/// through unchanged exactly like `std::env::var_os`.
///
/// @env type: path
/// @env default: null
/// @env description: Overrides the durable last-Kubernetes-benchmark handoff record path, normally `~/.aiperf/last_kube_benchmark.json`. Test-only isolation plumbing for running an isolated process; normal users never set this.
pub const AIPERF_LAST_KUBE_BENCHMARK_PATH_ENV: &str = "AIPERF_LAST_KUBE_BENCHMARK_PATH";

/// The target selected by a successful Kubernetes submission.
#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LastBenchmark {
    pub(crate) job_id: String,
    pub(crate) namespace: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) kind: Option<String>,
}

/// Persist the record atomically after, and only after, an API submission has
/// succeeded.  The optional environment override is intentionally test-only
/// plumbing for an isolated process; normal users always use `~/.aiperf`.
pub(crate) fn save_last_benchmark(record: &LastBenchmark) -> Result<()> {
    validate_record(record)?;
    let path = last_benchmark_path()?;
    let parent = path.parent().context("last benchmark path has no parent")?;
    ensure_safe_directory(parent)?;

    let payload = serde_json::to_vec(record).context("encode last benchmark record")?;
    // The create is exclusive: a temporary another process holds is skipped, never reused.
    let (temporary_name, file) =
        aiperf_core::fsio::staging_name::create_staged("last_kube_benchmark", |name| {
            create_private_new_file(&parent.join(name))
        })
        .with_context(|| format!("create private temporary record in {}", parent.display()))?;
    let temporary = parent.join(temporary_name);
    let published = write_private_new_file(file, &temporary, &payload).and_then(|()| {
        fs::rename(&temporary, &path).with_context(|| {
            format!(
                "atomically replace last benchmark record {}",
                path.display()
            )
        })
    });
    if published.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    published
}

/// Read a bounded, regular-file record.  Malformed or obsolete state is not a
/// usable target and is surfaced as an actionable error rather than guessed.
pub(crate) fn load_last_benchmark() -> Result<Option<LastBenchmark>> {
    let path = last_benchmark_path()?;
    let metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("inspect {}", path.display())),
    };
    ensure!(
        metadata.file_type().is_file(),
        "last benchmark record is not a regular file"
    );
    ensure!(
        metadata.len() <= MAX_RECORD_BYTES,
        "last benchmark record exceeds {MAX_RECORD_BYTES} bytes"
    );

    let mut file = OpenOptions::new()
        .read(true)
        .open(&path)
        .with_context(|| format!("open {}", path.display()))?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    std::io::Read::by_ref(&mut file)
        .take(MAX_RECORD_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len() as u64 <= MAX_RECORD_BYTES,
        "last benchmark record exceeds {MAX_RECORD_BYTES} bytes"
    );
    let mut record: LastBenchmark =
        serde_json::from_slice(&bytes).context("decode last benchmark record")?;
    if !matches!(
        record.kind.as_deref(),
        None | Some("AIPerfJob" | "AIPerfSweep" | "JobSet")
    ) {
        record.kind = None;
    }
    validate_record(&record)?;
    Ok(Some(record))
}

/// Clear only a record that refers to the exact deleted target.
pub(crate) fn clear_last_benchmark_if_matches(
    job_id: &str,
    namespace: &str,
    kind: Option<&str>,
) -> Result<()> {
    let Some(record) = load_last_benchmark()? else {
        return Ok(());
    };
    if record.job_id != job_id || record.namespace != namespace {
        return Ok(());
    }
    if kind.is_some()
        && record
            .kind
            .as_deref()
            .is_some_and(|saved| Some(saved) != kind)
    {
        return Ok(());
    }
    let path = last_benchmark_path()?;
    fs::remove_file(&path).with_context(|| format!("remove {}", path.display()))
}

fn last_benchmark_path() -> Result<PathBuf> {
    if let Some(path) = read_raw_os(AIPERF_LAST_KUBE_BENCHMARK_PATH_ENV) {
        return Ok(PathBuf::from(path));
    }
    let home = std::env::var_os("HOME").context("HOME is not set for Kubernetes target state")?;
    Ok(PathBuf::from(home)
        .join(".aiperf")
        .join("last_kube_benchmark.json"))
}

fn validate_record(record: &LastBenchmark) -> Result<()> {
    ensure!(
        !record.job_id.is_empty(),
        "last benchmark job_id must not be empty"
    );
    ensure!(
        !record.namespace.is_empty(),
        "last benchmark namespace must not be empty"
    );
    ensure!(
        matches!(
            record.kind.as_deref(),
            None | Some("AIPerfJob" | "AIPerfSweep" | "JobSet")
        ),
        "last benchmark kind must be AIPerfJob, AIPerfSweep or JobSet"
    );
    Ok(())
}

fn ensure_safe_directory(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => ensure!(
            metadata.file_type().is_dir(),
            "last benchmark directory is not a real directory"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir_all(path)
                .with_context(|| format!("create last benchmark directory {}", path.display()))?;
            let metadata = fs::symlink_metadata(path)
                .with_context(|| format!("inspect last benchmark directory {}", path.display()))?;
            ensure!(
                metadata.file_type().is_dir(),
                "last benchmark directory is not a real directory"
            );
        }
        Err(error) => return Err(error).with_context(|| format!("inspect {}", path.display())),
    }
    Ok(())
}

fn create_private_new_file(path: &Path) -> std::io::Result<std::fs::File> {
    #[cfg(unix)]
    use std::os::unix::fs::OpenOptionsExt;

    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    options.open(path)
}

fn write_private_new_file(mut file: std::fs::File, path: &Path, bytes: &[u8]) -> Result<()> {
    file.write_all(bytes)
        .with_context(|| format!("write private temporary record {}", path.display()))?;
    file.sync_all()
        .with_context(|| format!("sync private temporary record {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::{LastBenchmark, last_benchmark_path, load_last_benchmark, save_last_benchmark};

    static LAST_KUBE_BENCHMARK_ENVIRONMENT: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn rejects_unknown_kind_on_write() {
        let record = LastBenchmark {
            job_id: "job".to_owned(),
            namespace: "default".to_owned(),
            name: None,
            kind: Some("unexpected".to_owned()),
        };
        assert!(save_last_benchmark(&record).is_err());
    }

    #[test]
    fn absent_record_is_not_an_error() {
        let _guard = LAST_KUBE_BENCHMARK_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("state").join("last_kube_benchmark.json");
        // SAFETY: serialized by LAST_KUBE_BENCHMARK_ENVIRONMENT; removed below.
        unsafe {
            std::env::set_var("AIPERF_LAST_KUBE_BENCHMARK_PATH", &path);
        }
        let loaded = load_last_benchmark();
        // SAFETY: see above.
        unsafe {
            std::env::remove_var("AIPERF_LAST_KUBE_BENCHMARK_PATH");
        }
        assert!(!path.exists(), "the record must be absent for this test");
        assert!(
            matches!(loaded, Ok(None)),
            "a missing record is Ok(None), got {loaded:?}"
        );
    }

    #[test]
    fn last_benchmark_path_honors_override() {
        let _guard = LAST_KUBE_BENCHMARK_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // SAFETY: serialized by LAST_KUBE_BENCHMARK_ENVIRONMENT above; restored below.
        unsafe {
            std::env::remove_var("AIPERF_LAST_KUBE_BENCHMARK_PATH");
        }
        let default_path = last_benchmark_path().unwrap();
        assert!(default_path.ends_with(".aiperf/last_kube_benchmark.json"));

        unsafe {
            std::env::set_var(
                "AIPERF_LAST_KUBE_BENCHMARK_PATH",
                "/tmp/override-benchmark.json",
            );
        }
        assert_eq!(
            last_benchmark_path().unwrap(),
            std::path::PathBuf::from("/tmp/override-benchmark.json")
        );

        // SAFETY: see above.
        unsafe {
            std::env::remove_var("AIPERF_LAST_KUBE_BENCHMARK_PATH");
        }
    }

    fn record(job_id: &str) -> LastBenchmark {
        LastBenchmark {
            job_id: job_id.to_owned(),
            namespace: "default".to_owned(),
            name: None,
            kind: None,
        }
    }

    fn directory_names(directory: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(directory)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// Concurrent saves each stage under a distinct exclusive temporary, so every
    /// save succeeds, the record stays whole, and no temporary survives.
    #[test]
    fn concurrent_saves_publish_whole_records_and_leave_no_temporary() {
        let _guard = LAST_KUBE_BENCHMARK_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("state");
        let path = state.join("last_kube_benchmark.json");
        // SAFETY: serialized by LAST_KUBE_BENCHMARK_ENVIRONMENT; removed below.
        unsafe {
            std::env::set_var("AIPERF_LAST_KUBE_BENCHMARK_PATH", &path);
        }
        std::thread::scope(|scope| {
            for worker in 0..8 {
                scope.spawn(move || {
                    for round in 0..8 {
                        save_last_benchmark(&record(&format!("job-{worker}-{round}"))).unwrap();
                    }
                });
            }
        });
        let loaded = load_last_benchmark().unwrap().expect("record published");
        assert!(loaded.job_id.starts_with("job-"));
        assert_eq!(directory_names(&state), ["last_kube_benchmark.json"]);
        // SAFETY: see above.
        unsafe {
            std::env::remove_var("AIPERF_LAST_KUBE_BENCHMARK_PATH");
        }
    }

    /// A staged name another writer holds at the exact forced ordinals is
    /// skipped and left untouched.
    #[test]
    fn a_staged_name_held_by_another_writer_is_skipped_not_truncated() {
        use aiperf_core::fsio::staging_name::{force_ordinals_from, staging_name};
        let _guard = LAST_KUBE_BENCHMARK_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("state");
        let path = state.join("last_kube_benchmark.json");
        std::fs::create_dir_all(&state).unwrap();
        let held: Vec<String> = (50..53)
            .map(|ordinal| staging_name("last_kube_benchmark", std::process::id(), ordinal))
            .collect();
        for name in &held {
            std::fs::write(state.join(name), b"foreign").unwrap();
        }
        // SAFETY: serialized by LAST_KUBE_BENCHMARK_ENVIRONMENT; removed below.
        unsafe {
            std::env::set_var("AIPERF_LAST_KUBE_BENCHMARK_PATH", &path);
        }
        let forced = force_ordinals_from(50);
        save_last_benchmark(&record("job")).unwrap();
        assert_eq!(forced.next_ordinal(), 54, "three held names, one free");
        drop(forced);
        assert_eq!(load_last_benchmark().unwrap().unwrap().job_id, "job");
        for name in &held {
            assert_eq!(std::fs::read(state.join(name)).unwrap(), b"foreign");
        }
        assert_eq!(directory_names(&state).len(), 4);
        // SAFETY: see above.
        unsafe {
            std::env::remove_var("AIPERF_LAST_KUBE_BENCHMARK_PATH");
        }
    }

    /// A refused publication removes only its own temporary and leaves the
    /// obstructing entry untouched.
    #[test]
    fn a_failed_publication_removes_its_temporary() {
        let _guard = LAST_KUBE_BENCHMARK_ENVIRONMENT
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let root = tempfile::tempdir().unwrap();
        let state = root.path().join("state");
        let path = state.join("last_kube_benchmark.json");
        std::fs::create_dir_all(path.join("occupied")).unwrap();
        // SAFETY: serialized by LAST_KUBE_BENCHMARK_ENVIRONMENT; removed below.
        unsafe {
            std::env::set_var("AIPERF_LAST_KUBE_BENCHMARK_PATH", &path);
        }
        assert!(save_last_benchmark(&record("job")).is_err());
        assert_eq!(directory_names(&state), ["last_kube_benchmark.json"]);
        assert_eq!(directory_names(&path), ["occupied"]);
        // SAFETY: see above.
        unsafe {
            std::env::remove_var("AIPERF_LAST_KUBE_BENCHMARK_PATH");
        }
    }
}
