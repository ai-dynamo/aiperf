// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exact local engine process custody. This is not evidence that remote task Pods stopped.

use std::io;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Child, Command, ExitStatus};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::timeout;

use crate::kube::deployment::authority::EngineState;

/// A local process transition failed; errors never contain command arguments or environment.
#[derive(Debug, thiserror::Error)]
pub enum ProcessError {
    /// The exact engine process could not be created or observed.
    #[error("detached eval engine process operation failed: {0}")]
    Io(#[from] io::Error),
    /// The requested transition does not match observed kernel state.
    #[error("detached eval engine process transition is invalid")]
    State,
    /// Kill was requested but exact exit/reaping was not observed within the cleanup allowance.
    #[error("detached eval engine termination remains uncertain")]
    CleanupUncertain,
}

/// One exact engine child and its never-reused, child-owned process group.
/// The caller owns authority policy; this mechanism never renews a Lease or writes a run root.
pub struct NativeEngine {
    child: Child,
    pgid: libc::pid_t,
    state: EngineState,
    exit: Option<ExitStatus>,
}

impl NativeEngine {
    /// Starts an already-authorized trusted command in a dedicated process group.
    /// Native role composition supplies the exact executable and fixed hidden role flag.
    pub fn spawn(mut command: Command) -> Result<Self, ProcessError> {
        command.process_group(0);
        // SAFETY: pre_exec performs only stack initialization and the
        // async-signal-safe mask syscall. It never allocates or invokes Rust locks.
        unsafe {
            command.pre_exec(|| {
                let mut mask: libc::sigset_t = std::mem::zeroed();
                if libc::sigemptyset(&mut mask) != 0 {
                    return Err(io::Error::last_os_error());
                }
                let result = libc::pthread_sigmask(libc::SIG_SETMASK, &mask, std::ptr::null_mut());
                if result != 0 {
                    return Err(io::Error::from_raw_os_error(result));
                }
                Ok(())
            });
        }
        // Registered after the mask reset so hook order preserves the original
        // mask/prctl sequence and its spawn-error behavior.
        aiperf_core::fsio::process::set_parent_death_signal(&mut command);
        let child = command.spawn()?;
        let pgid = libc::pid_t::try_from(child.id()).map_err(|_| ProcessError::State)?;
        Ok(Self {
            child,
            pgid,
            state: EngineState::Running,
            exit: None,
        })
    }

    /// Last kernel-observed state. StopRequested explicitly is not stop acknowledgement.
    pub fn state(&self) -> EngineState {
        self.state
    }

    /// The retained exact exit status, when observed and reaped.
    pub fn exit_status(&self) -> Option<ExitStatus> {
        self.exit
    }

    fn signal(&mut self, signal: libc::c_int) -> Result<(), ProcessError> {
        if self.state == EngineState::Exited {
            return Ok(());
        }
        // SAFETY: pgid is the positive PID returned for our child, which made
        // itself process-group leader before exec. No name matching is used.
        if unsafe { libc::kill(-self.pgid, signal) } != 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error.into());
            }
            self.poll()?;
            if self.state != EngineState::Exited {
                return Err(ProcessError::CleanupUncertain);
            }
        }
        Ok(())
    }

    /// Requests a whole-engine pause. Await poll's Stopped before any future continue.
    pub fn request_pause(&mut self) -> Result<(), ProcessError> {
        if self.state != EngineState::Running {
            return Err(ProcessError::State);
        }
        self.signal(libc::SIGSTOP)?;
        if self.state != EngineState::Exited {
            self.state = EngineState::StopRequested;
        }
        Ok(())
    }

    /// Continues only an observed-stopped engine, after the caller revalidates authority.
    /// The caller publishes the shared budget pause offset before making this call.
    pub fn resume(&mut self) -> Result<(), ProcessError> {
        if self.state != EngineState::Stopped {
            return Err(ProcessError::State);
        }
        self.signal(libc::SIGCONT)?;
        if self.state != EngineState::Exited {
            self.state = EngineState::Running;
        }
        Ok(())
    }

    /// Delivers cooperative cancellation only while the engine is authorized and running.
    /// The supervisor must bound the drain allowance and then call kill_and_reap;
    /// delivery of SIGTERM alone establishes neither exit nor resource release.
    pub fn request_cancel(&mut self) -> Result<(), ProcessError> {
        if self.state != EngineState::Running {
            return Err(ProcessError::State);
        }
        self.signal(libc::SIGTERM)
    }

    /// Polls exact child transitions, consuming stop/continue acknowledgement or terminal status.
    /// As namespace PID1 this is also the sole adopted-child reaper: no competing
    /// waitpid owner may consume the engine's terminal evidence. Other processes
    /// poll only their exact engine, never unrelated application children.
    /// Merely sending a signal, PID absence, or a Lease timeout never establishes exit.
    pub fn poll(&mut self) -> Result<EngineState, ProcessError> {
        if self.state == EngineState::Exited {
            return Ok(self.state);
        }
        // SAFETY: getpid has no pointer arguments or side effects.
        let is_pid1 = unsafe { libc::getpid() } == 1;
        let selector = if is_pid1 { -1 } else { self.pgid };
        // Bound reaping work so an orphan burst cannot starve authority renewal.
        for _ in 0..64 {
            let mut status = 0;
            // SAFETY: status is writable stack storage. PID1 owns all adopted
            // children; elsewhere only our exact unreaped engine is selected.
            let observed = unsafe {
                libc::waitpid(
                    selector,
                    &mut status,
                    libc::WNOHANG | libc::WUNTRACED | libc::WCONTINUED,
                )
            };
            if observed < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error.into());
            }
            if observed == 0 {
                break;
            }
            if observed == self.pgid {
                self.observe_status(status);
                if self.state == EngineState::Exited {
                    break;
                }
            }
        }
        Ok(self.state)
    }

    fn observe_status(&mut self, status: libc::c_int) {
        if libc::WIFEXITED(status) || libc::WIFSIGNALED(status) {
            self.exit = Some(ExitStatus::from_raw(status));
            self.state = EngineState::Exited;
        } else if libc::WIFSTOPPED(status) {
            // Any observed stop is continued only by the authority guard, even
            // if it was externally requested rather than our own SIGSTOP.
            self.state = EngineState::Stopped;
        } else if libc::WIFCONTINUED(status) {
            self.state = EngineState::Running;
        }
    }

    /// Kills and reaps this exact local engine. Timeout retains uncertainty, not a release claim.
    pub async fn kill_and_reap(
        &mut self,
        clock: Rc<dyn Clock>,
        allowance_ns: i64,
    ) -> Result<ExitStatus, ProcessError> {
        self.signal(libc::SIGKILL)?;
        let poll_clock = clock.clone();
        timeout(&clock, allowance_ns, async {
            loop {
                if self.poll()? == EngineState::Exited {
                    return self.exit.ok_or(ProcessError::State);
                }
                poll_clock.clone().sleep(1_000_000).await;
            }
        })
        .await
        .map_err(|_| ProcessError::CleanupUncertain)?
    }
}

impl Drop for NativeEngine {
    fn drop(&mut self) {
        if self.state != EngineState::Exited {
            // Last-resort local custody only. PID1 namespace teardown is the
            // terminal backstop; the operator still requires observed Pod death.
            let _ = self.signal(libc::SIGKILL);
            let _ = self.child.try_wait();
        }
    }
}
