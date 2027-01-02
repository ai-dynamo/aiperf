// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-environment serialization for tests that mutate shared variables.
//!
//! `std::env::set_var`/`remove_var` are process-global (and `unsafe` in
//! edition 2024), so every test that writes `HOME` holds `HOME_ENV_LOCK` for
//! the whole mutate-assert-restore span — currently the CLI read-path tests
//! in `profile.rs` and the kube config-path test in `kube.rs`. Tests that
//! only read `HOME` and pass under any valid value (e.g.
//! `kube::state::tests::last_benchmark_path_honors_override`) need no lock.

/// Serializes every test in this crate that mutates a Config-v2 env field
/// variable (`AIPERF_RANDOM_SEED`, `AIPERF_ENDPOINT__*`,
/// `AIPERF_DATASET__TURNS__*`) against every other such test in this process,
/// per this repo's testing convention for shared-process environment-variable
/// tests, so two modules never race on the same variable name.
pub(crate) static CONFIG_ENV_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Serializes tests that mutate the process `HOME` variable.
pub(crate) static HOME_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Serializes tests that mutate the process `COLUMNS` variable.
pub(crate) static COLUMNS_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Restores the previous `COLUMNS` value on drop.
pub(crate) struct ColumnsRestore {
    previous: Option<std::ffi::OsString>,
}

impl ColumnsRestore {
    pub(crate) fn set(columns: usize) -> Self {
        let previous = std::env::var_os("COLUMNS");
        // SAFETY: the caller holds COLUMNS_ENV_LOCK for this process-env
        // mutation.
        unsafe { std::env::set_var("COLUMNS", columns.to_string()) };
        Self { previous }
    }
}

impl Drop for ColumnsRestore {
    fn drop(&mut self) {
        // SAFETY: the caller holds COLUMNS_ENV_LOCK until this restoration
        // completes.
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var("COLUMNS", value),
                None => std::env::remove_var("COLUMNS"),
            }
        }
    }
}

/// Restores the previous `HOME` value on drop.
pub(crate) struct HomeRestore {
    previous: Option<std::ffi::OsString>,
}

impl HomeRestore {
    pub(crate) fn set(home: &std::path::Path) -> Self {
        let previous = std::env::var_os("HOME");
        // SAFETY: the caller holds HOME_ENV_LOCK for this process-env mutation.
        unsafe { std::env::set_var("HOME", home) };
        Self { previous }
    }
}

impl Drop for HomeRestore {
    fn drop(&mut self) {
        // SAFETY: the caller holds HOME_ENV_LOCK until this restoration
        // completes.
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var("HOME", value),
                None => std::env::remove_var("HOME"),
            }
        }
    }
}
