// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Child-process custody shared by native launchers.

use std::process::Command;

/// Arm a kernel-backed parent-death signal and close the fork-to-install race.
///
/// The expected parent is captured before the fork. If that parent dies before
/// this `pre_exec` hook runs, `getppid` already names the adopting subreaper,
/// which need not be PID 1; comparing against the captured identity handles that
/// case without killing a child whose live parent legitimately is PID 1.
/// Non-Linux platforms retain the existing no-op behavior.
#[cfg(target_os = "linux")]
pub fn set_parent_death_signal(command: &mut Command) {
    use std::os::unix::process::CommandExt;

    // SAFETY: getpid has no pointer arguments or side effects.
    let expected_parent_pid = unsafe { libc::getpid() };
    // SAFETY: `pre_exec` runs in the forked child before `exec`; `prctl`,
    // `getppid` and `raise` are async-signal-safe and touch no shared state.
    unsafe {
        command.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::getppid() != expected_parent_pid {
                libc::raise(libc::SIGKILL);
                return Err(std::io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}

/// Retain the platform-specific no-op on targets without `PR_SET_PDEATHSIG`.
#[cfg(not(target_os = "linux"))]
pub fn set_parent_death_signal(_command: &mut Command) {}

/// Start the child in a new session, making it the leader of a fresh process
/// group, so a group-wide signal reaches the command and every descendant that
/// outlives its direct parent.
#[cfg(unix)]
pub fn start_new_session(command: &mut Command) {
    use std::os::unix::process::CommandExt;

    // SAFETY: `setsid` is async-signal-safe and runs in the forked child before
    // `exec`.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

#[cfg(all(test, target_os = "linux"))]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "panic-lint ratchet: test module under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests;
