// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Child-process signal handling shared by every library that spawns a child
//! which must inherit the command host's cancellation contract.

use std::process::Command;

/// Reset the child's signal mask.
///
/// The command host blocks SIGINT/SIGTERM in its main-thread mask for every
/// non-execute-mode invocation; that mask is inherited across fork+exec. A
/// library that installs its own shutdown handling also blocks it, so
/// resetting it here is required, not just insurance.
#[cfg(unix)]
pub fn unblock_signals_in_child(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    // SAFETY: only async-signal-safe work runs in the post-fork/pre-exec child.
    // `SigSet::empty` touches only stack memory and `thread_set_mask` calls
    // `pthread_sigmask`, which POSIX lists as async-signal-safe.
    unsafe {
        command.pre_exec(|| {
            nix::sys::signal::SigSet::empty()
                .thread_set_mask()
                .map_err(|errno| std::io::Error::from_raw_os_error(errno as i32))
        });
    }
}

#[cfg(not(unix))]
pub fn unblock_signals_in_child(_command: &mut Command) {}
