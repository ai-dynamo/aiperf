// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! On-disk peer fixtures shared by native tokenizer coordination tests.

use std::path::PathBuf;

/// Cache-scoped namespace used by these peer fixtures.
pub(crate) fn lock_directory() -> PathBuf {
    let cache = std::env::var_os("HF_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let home = std::env::var_os("HOME").unwrap_or_default();
            PathBuf::from(home).join(".cache").join("huggingface")
        });
    cache.join("aiperf-tokenizer-locks")
}

/// Map a repository ID to its shared on-disk basename.
pub(crate) fn lock_name(repository: &str) -> String {
    repository.replace('/', "--")
}

/// Remove this fixture's lock and done markers.
pub(crate) fn cleanup_lock_files(repository: &str) {
    let dir = lock_directory();
    let _ = std::fs::create_dir_all(&dir);
    let lock_path = dir.join(format!("{}.lock", lock_name(repository)));
    let marker_path = dir.join(format!("{}.done", lock_name(repository)));
    std::fs::remove_file(&lock_path).ok();
    std::fs::remove_file(&marker_path).ok();
}

/// An actual foreign-holder lock file, released when this fixture is dropped.
pub(crate) struct HeldLock {
    lock_path: PathBuf,
}

impl HeldLock {
    /// Create one exclusive lock in the isolated cache namespace.
    pub(crate) fn acquire(repository: &str) -> Self {
        let dir = lock_directory();
        std::fs::create_dir_all(&dir).expect("create fixture lock directory");
        let lock_path = dir.join(format!("{}.lock", lock_name(repository)));
        let _file = std::fs::File::create_new(&lock_path).expect("holder must acquire lock");
        Self { lock_path }
    }
}

impl Drop for HeldLock {
    fn drop(&mut self) {
        std::fs::remove_file(&self.lock_path).ok();
    }
}
