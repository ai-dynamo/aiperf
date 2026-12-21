// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process supervision shared by the CLI e2e and dry-run streaming
//! product fixtures: spawn a child `aiperf`, drain its pipes off the hot
//! wait loop, deliver SIGINT with a SIGKILL grace escalation, and always
//! reap it — even when the owning row panics.

use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Interval between `try_wait` polls while a child is still running.
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Process exit code and captured stdout/stderr of one completed child.
pub struct SupervisedChildOutcome {
    /// Exit code, or `-1` when the child was terminated by signal.
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
}

/// A child `aiperf` process that is always joined, even when a row panics.
pub struct SupervisedChild {
    pub child: Child,
    stdout: Option<std::thread::JoinHandle<String>>,
    stderr: Option<std::thread::JoinHandle<String>>,
}

impl SupervisedChild {
    /// Spawns `binary` with `args`, draining stdout/stderr on their own
    /// threads so a child that fills a 64 KiB pipe buffer while the caller
    /// is parked never deadlocks against a reader that never runs.
    pub fn spawn(binary: impl AsRef<Path>, args: &[String]) -> Self {
        let mut child = Command::new(binary.as_ref())
            .args(args)
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env("MALLOC_ARENA_MAX", "2")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn aiperf");
        let stdout = child.stdout.take().map(drain);
        let stderr = child.stderr.take().map(drain);
        Self {
            child,
            stdout,
            stderr,
        }
    }

    /// Deliver SIGINT, escalate to SIGKILL after `grace`, then join.
    pub fn terminate(mut self, grace: Duration) -> SupervisedChildOutcome {
        signal_interrupt(&self.child);
        let started = Instant::now();
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) if started.elapsed() > grace => {
                    let _ = self.child.kill();
                    break;
                }
                Ok(None) => std::thread::sleep(POLL_INTERVAL),
                Err(_) => break,
            }
        }
        self.join()
    }

    pub fn join(mut self) -> SupervisedChildOutcome {
        let status = self.child.wait().ok();
        let stdout = self.stdout.take().map(join_drain).unwrap_or_default();
        let stderr = self.stderr.take().map(join_drain).unwrap_or_default();
        SupervisedChildOutcome {
            exit_code: status.as_ref().and_then(ExitStatus::code).unwrap_or(-1),
            stdout,
            stderr,
        }
    }
}

impl Drop for SupervisedChild {
    fn drop(&mut self) {
        // Never leak a child, even when a row panicked mid-run.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn drain<R: Read + Send + 'static>(mut reader: R) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let mut buffer = Vec::new();
        let _ = reader.read_to_end(&mut buffer);
        String::from_utf8_lossy(&buffer).into_owned()
    })
}

fn join_drain(handle: std::thread::JoinHandle<String>) -> String {
    handle.join().unwrap_or_default()
}

/// Send SIGINT so the product's own handler can flush partial artifacts.
#[cfg(unix)]
fn signal_interrupt(child: &Child) {
    // SAFETY: `kill(2)` with a pid this process owns and a valid signal
    // number. The child is still referenced here, so the pid cannot have
    // been reaped and reused.
    unsafe {
        libc::kill(child.id() as libc::pid_t, libc::SIGINT);
    }
}

/// Non-unix stub: the caller falls through to the hard `kill()` escalation.
#[cfg(not(unix))]
fn signal_interrupt(_child: &Child) {}
