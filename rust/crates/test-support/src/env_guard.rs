// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Panic-safe process-environment mutation for unit tests.
//!
//! Process environment is shared by every test thread, so a test that mutates
//! it must (1) guarantee that no other thread is concurrently reading or
//! mutating the environment and (2) restore the previous value on unwind.
//! Hand-rolled `set_var` ... `remove_var` sequences do neither on panic: the
//! assertion that fails between them leaves the variable set and contaminates
//! later tests. [`EnvVarRestore`] restores in `Drop`, which runs during unwind.
//!
//! The caller owns the serialization discipline. Most routed callers hold a
//! module-owned lock (`DISTRIBUTED_ENV_LOCK`, `INHERITED_DESCRIPTOR_ENV_LOCK`,
//! `OTEL_ENV_LOCK`, `EXPORT_SUBDIR_ENV_LOCK`) rather than one binary-wide lock;
//! [`env_lock`] is the poison-tolerant per-binary default for callers that have
//! no narrower lock of their own. A `Drop` restore is only race-free while that
//! discipline holds.

use std::ffi::{OsStr, OsString};
use std::sync::{Mutex, MutexGuard, PoisonError};

static ENV_LOCK: Mutex<()> = Mutex::new(());

/// Serializes env-mutating tests in this test binary. A panicking test poisons
/// a plain `Mutex`; the lock guards no data, so poison is ignored instead of
/// cascading failures into every later env test.
pub fn env_lock() -> MutexGuard<'static, ()> {
    ENV_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Sets or clears one variable for the guard's lifetime and restores the prior
/// value (or absence) on drop, including during unwind.
pub struct EnvVarRestore {
    key: &'static str,
    previous: Option<OsString>,
}

impl EnvVarRestore {
    /// Set `key` to `value`.
    pub fn set(key: &'static str, value: impl AsRef<OsStr>) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: the caller guarantees no concurrent environment access for
        // this mutation.
        unsafe { std::env::set_var(key, value) };
        Self { key, previous }
    }

    /// Clear `key`, so a test can exercise a compiled-in default even when the
    /// developer's own environment sets it.
    pub fn unset(key: &'static str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: the caller guarantees no concurrent environment access for
        // this mutation.
        unsafe { std::env::remove_var(key) };
        Self { key, previous }
    }
}

impl Drop for EnvVarRestore {
    fn drop(&mut self) {
        // SAFETY: the caller guarantees no concurrent environment access until
        // restoration.
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}
