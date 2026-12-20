// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real subprocess cleanup checks. The two lifecycle cases bound the live child
//! with generous real-clock watchdogs rather than virtual-time assumptions
//! about kernel scheduling, and run explicitly in the serial timing tier. The
//! LocalSet remains alive after caller cancellation.
//!
//! The undelivered-request cases need no watchdog subtlety: the request is
//! larger than any pipe buffer, so a child that never reads it always fails the
//! write, and the assertion is about classification rather than elapsed time.
//!
//! The oversized-output case additionally drives the role's own deadline and
//! termination grace from a virtual clock. That split is deliberate: the grace
//! is a production deadline, and a real process only runs its TERM trap once
//! the kernel schedules it. On a loaded host the child can be descheduled past
//! the 5s grace, which SIGKILLs it before the trap writes its marker — a
//! correct product outcome, but a false failure for a test asserting the trap
//! ran. Freezing the grace keeps the child's scheduling independent of the
//! assertion; each real watchdog still bounds its own wait, so a genuinely
//! stuck child fails rather than hangs.

use std::{
    ffi::CString,
    future::Future,
    io::{self, Read},
    os::unix::{
        ffi::OsStrExt,
        fs::{OpenOptionsExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    rc::Rc,
    time::Duration,
};

use aiperf_kube::operator::engine::{
    clock::EngineClock,
    native_binary::resolve_native_binary,
    native_role::{NativeRoleError, run_bounded_native_role},
};
use futures::future::{Either, select};
use tokio::io::unix::AsyncFd;

struct Fixture {
    _directory: tempfile::TempDir,
    binary: PathBuf,
    ready: AsyncFd<std::fs::File>,
    _block_writer: std::fs::File,
    arguments: Vec<String>,
    marker: PathBuf,
}

impl Fixture {
    fn new(mode: &str) -> Self {
        let directory = tempfile::tempdir().expect("fixture directory");
        let ready = directory.path().join("ready.fifo");
        let blocked = directory.path().join("block.fifo");
        let marker = directory.path().join("term.marker");
        let script = directory.path().join("native-role");
        for path in [&ready, &blocked] {
            let name = CString::new(path.as_os_str().as_bytes()).expect("fixture path has no NUL");
            // SAFETY: the pointer is a live NUL-terminated path in our private
            // temporary directory; no shared or caller-controlled path is used.
            assert_eq!(
                unsafe { libc::mkfifo(name.as_ptr(), 0o600) },
                0,
                "mkfifo: {}",
                io::Error::last_os_error()
            );
        }
        // Opening both ends avoids a blocking open and keeps EOF from waking
        // the shell's builtin read. No auxiliary sleep/cat process is spawned.
        let ready_file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open(&ready)
            .expect("ready FIFO");
        let block_writer = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&blocked)
            .expect("blocking FIFO");
        std::fs::write(&script, b"#!/bin/sh\ntrap 'printf \"TERM\\n\" > \"$3\"; exit 0' TERM\nprintf '%s\\n' \"$$\" > \"$1\"\nif [ \"$4\" = oversize ]; then printf '%0512d' 0; fi\nIFS= read -r ignored < \"$2\"\n").expect("script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o700))
            .expect("executable script");
        let arguments = vec![
            ready.to_string_lossy().into_owned(),
            blocked.to_string_lossy().into_owned(),
            marker.to_string_lossy().into_owned(),
            mode.to_owned(),
        ];
        Self {
            binary: resolve_native_binary(Some(&script)).expect("resolve fixture"),
            _directory: directory,
            // SAFETY: the FIFO file keeps its descriptor open and stable for
            // the entire `AsyncFd` registration lifetime.
            ready: unsafe { AsyncFd::register(ready_file) }.expect("nonblocking readiness FIFO"),
            _block_writer: block_writer,
            arguments,
            marker,
        }
    }

    async fn pid(&mut self, clock: &EngineClock) -> libc::pid_t {
        bounded(
            clock,
            async {
                let mut bytes = Vec::new();
                loop {
                    let mut readiness = self.ready.readable().await.expect("FIFO readiness");
                    let mut chunk = [0_u8; 32];
                    let count = match readiness.try_io(|fd| {
                        let mut file = fd.get_ref();
                        file.read(&mut chunk)
                    }) {
                        Ok(result) => result.expect("PID bytes"),
                        Err(_) => continue,
                    };
                    assert_ne!(count, 0, "child readiness closed before PID");
                    bytes.extend_from_slice(&chunk[..count]);
                    assert!(bytes.len() <= 32, "PID line exceeds bound");
                    if bytes.contains(&b'\n') {
                        return std::str::from_utf8(&bytes)
                            .expect("ASCII PID")
                            .trim()
                            .parse()
                            .expect("child PID");
                    }
                }
            },
            "child readiness",
        )
        .await
    }
}

async fn bounded<T>(clock: &EngineClock, future: impl Future<Output = T>, phase: &str) -> T {
    futures::pin_mut!(future);
    match select(future, clock.sleep(Duration::from_secs(10))).await {
        Either::Left((value, _)) => value,
        Either::Right(_) => panic!("{phase} did not finish within the subprocess test watchdog"),
    }
}

fn is_reaped(pid: libc::pid_t) -> bool {
    // SAFETY: signal zero only probes existence; it never signals an unrelated
    // process even if the kernel has already reused this PID.
    let result = unsafe { libc::kill(pid, 0) };
    if result == 0 {
        return false;
    }
    let error = io::Error::last_os_error();
    assert_eq!(
        error.raw_os_error(),
        Some(libc::ESRCH),
        "PID probe: {error}"
    );
    true
}

async fn await_marker(clock: &EngineClock, marker: &Path) {
    bounded(
        clock,
        async {
            loop {
                match tokio::fs::read(marker).await {
                    Ok(bytes) if bytes == b"TERM\n" => return,
                    Ok(bytes) => assert!(bytes.is_empty(), "unexpected TERM marker bytes"),
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => panic!("TERM marker read: {error}"),
                }
                clock.sleep(Duration::from_millis(10)).await;
            }
        },
        "SIGTERM handler",
    )
    .await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "real subprocess lifecycle watchdog; run exact in the serial timing tier"]
async fn cancelled_caller_runs_term_cleanup_and_reaps_child() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock = EngineClock::real().expect("clock");
            let mut fixture = Fixture::new("blocked");
            let binary = fixture.binary.clone();
            let arguments = fixture.arguments.clone();
            let caller_clock = clock.clone();
            let caller = tokio::task::spawn_local(async move {
                let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
                run_bounded_native_role(
                    &caller_clock,
                    &binary,
                    &arguments,
                    b"{}",
                    1024,
                    1024,
                    60.0,
                    "test role",
                )
                .await
            });
            let pid = fixture.pid(&clock).await;
            caller.abort();
            assert!(
                bounded(&clock, caller, "caller cancellation")
                    .await
                    .expect_err("cancelled caller")
                    .is_cancelled()
            );
            await_marker(&clock, &fixture.marker).await;
            bounded(
                &clock,
                async {
                    while !is_reaped(pid) {
                        clock.sleep(Duration::from_millis(10)).await;
                    }
                },
                "child reap",
            )
            .await;
            assert_eq!(
                std::fs::read(&fixture.marker).expect("TERM marker"),
                b"TERM\n"
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "real subprocess lifecycle watchdog; run exact in the serial timing tier"]
async fn oversized_output_is_reaped_before_the_caller_observes_failure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            // The watchdog stays real so a genuinely stuck child still fails.
            let watchdog = EngineClock::real().expect("clock");
            // The role's deadline and grace are virtual: the grace must not
            // race the child's real scheduling, or a loaded host turns the
            // documented SIGKILL escalation into a missing TERM marker.
            let role_clock =
                EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0)
                    .expect("virtual clock");
            let mut fixture = Fixture::new("oversize");
            let binary = fixture.binary.clone();
            let arguments = fixture.arguments.clone();
            let caller = tokio::task::spawn_local(async move {
                let arguments: Vec<&str> = arguments.iter().map(String::as_str).collect();
                run_bounded_native_role(
                    &role_clock,
                    &binary,
                    &arguments,
                    b"{}",
                    64,
                    1024,
                    60.0,
                    "test role",
                )
                .await
            });
            let pid = fixture.pid(&watchdog).await;
            let outcome = bounded(&watchdog, caller, "oversized-output cleanup")
                .await
                .expect("caller task");
            assert!(matches!(outcome, Err(NativeRoleError::ResponseTooLarge(_))));
            assert_eq!(
                std::fs::read(&fixture.marker).expect("cleanup preceded failure"),
                b"TERM\n"
            );
            assert!(
                is_reaped(pid),
                "failure was delivered while the child was still alive or a zombie"
            );
        })
        .await;
}

/// Write a script that fails without ever reading its request.
fn script_that_ignores_stdin(directory: &tempfile::TempDir, body: &str) -> PathBuf {
    let path = directory.path().join("ignores-stdin");
    std::fs::write(&path, format!("#!/bin/sh\n{body}")).expect("write fixture script");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("make fixture script executable");
    path
}

/// A request larger than any pipe buffer, so a child that exits without reading
/// is guaranteed to fail the write. Linux's default pipe capacity is 64 KiB and
/// `pipe-max-size` defaults to 1 MiB, so 2 MiB cannot be buffered.
const UNDELIVERABLE_REQUEST_BYTES: usize = 2 * 1024 * 1024;

/// A role that exits before consuming its request still reports its own status
/// and stderr.
///
/// The write fails with `EPIPE`; that is not itself a transport failure, and
/// discarding it as one hid the child's diagnostic. Oversizing the request
/// makes the race deterministic instead of scheduling-dependent.
#[tokio::test(flavor = "current_thread")]
async fn undelivered_request_still_reports_the_child_status_and_stderr() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock = EngineClock::real().expect("clock");
            let directory = tempfile::tempdir().expect("fixture directory");
            let script = script_that_ignores_stdin(&directory, "echo boom >&2\nexit 1\n");
            let outcome = run_bounded_native_role(
                &clock,
                &script,
                &[],
                &vec![b'x'; UNDELIVERABLE_REQUEST_BYTES],
                1024,
                1024,
                60.0,
                "test role",
            )
            .await
            .expect("the child's own exit status is the result");
            assert_eq!(outcome.return_code, 1, "the child's status is reported");
            assert_eq!(
                outcome.stderr, b"boom\n",
                "the child's stderr survives the failed request write"
            );
        })
        .await;
}

/// Fail-closed: a child that exits 0 without ever receiving its request is a
/// transport failure, never an accepted request.
#[tokio::test(flavor = "current_thread")]
async fn undelivered_request_that_exits_zero_is_a_transport_failure() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock = EngineClock::real().expect("clock");
            let directory = tempfile::tempdir().expect("fixture directory");
            let script = script_that_ignores_stdin(&directory, "exit 0\n");
            let error = run_bounded_native_role(
                &clock,
                &script,
                &[],
                &vec![b'x'; UNDELIVERABLE_REQUEST_BYTES],
                1024,
                1024,
                60.0,
                "test role",
            )
            .await
            .expect_err("a request that never arrived is not an accepted request");
            assert!(
                matches!(error, NativeRoleError::Transport(_)),
                "an undelivered request is a transport failure: {error:?}"
            );
            assert!(
                error.to_string().contains("without receiving its request"),
                "the failure names the cause: {error}"
            );
        })
        .await;
}
