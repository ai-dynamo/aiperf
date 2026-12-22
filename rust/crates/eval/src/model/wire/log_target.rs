// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The run-log hook the CLI's sinks bind on. The file-only tracing target
//! is `aiperf_core::config::logging::FILE_ONLY_TARGET`.

/// Observer of a freshly created eval run directory.
static RUN_DIR_CREATED_HOOK: std::sync::OnceLock<fn(&std::path::Path)> = std::sync::OnceLock::new();

/// Registers the process-wide observer called, once per fresh run, right after
/// the engine creates the run directory (the CLI binds `logs/aiperf.log`
/// there). A typed hook, not a log event, so log verbosity cannot filter it
/// away. Later registrations are ignored.
pub fn set_run_dir_created_hook(hook: fn(&std::path::Path)) {
    let _ = RUN_DIR_CREATED_HOOK.set(hook);
}

/// Tells the registered observer that `run_dir` now exists.
pub fn notify_run_dir_created(run_dir: &std::path::Path) {
    if let Some(hook) = RUN_DIR_CREATED_HOOK.get() {
        hook(run_dir);
    }
}
