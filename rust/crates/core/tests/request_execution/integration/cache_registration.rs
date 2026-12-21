// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Isolated OS-thread cache registration proof.

use aiperf_core::request_execution::token_accounting::InputCacheRegistrationProbe;
use std::sync::Arc;
use uuid::Uuid;

const CACHE_REGISTRATION_CHILD_ENV: &str = "AIPERF_TEST_CACHE_REGISTRATION_CHILD";
const CACHE_REGISTRATION_PROBE_MARKER: &str = "registration-probe-ran";

struct RegistrationChild {
    child: std::process::Child,
    reaped_or_attempted: bool,
}

impl RegistrationChild {
    fn stop_and_reap(&mut self) -> Result<(), String> {
        if self.reaped_or_attempted {
            return Ok(());
        }
        self.reaped_or_attempted = true;
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return Ok(());
        }
        let kill_error = self.child.kill().err();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => {
                    return kill_error.map_or(Ok(()), |error| {
                        Err(format!("kill failed: {error}; child reaped"))
                    });
                }
                result if std::time::Instant::now() >= deadline => {
                    return Err(format!(
                        "could not reap within 5 seconds; kill error: {kill_error:?}; poll: {result:?}"
                    ));
                }
                _ => std::thread::sleep(std::time::Duration::from_millis(10)),
            }
        }
    }
}

impl Drop for RegistrationChild {
    fn drop(&mut self) {
        if let Err(error) = self.stop_and_reap() {
            eprintln!("registration child cleanup: {error}");
        }
    }
}

struct RegistrationCapture(std::path::PathBuf);

impl RegistrationCapture {
    fn create() -> Result<(Self, std::fs::File), String> {
        let path = std::env::temp_dir().join(format!("aiperf-registration-{}", Uuid::new_v4()));
        let file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|error| format!("create child capture: {error}"))?;
        Ok((Self(path), file))
    }

    fn read(&self) -> String {
        match std::fs::read(&self.0) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(error) => format!("capture read failed: {error}"),
        }
    }
}

impl Drop for RegistrationCapture {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_file(&self.0) {
            eprintln!("registration capture cleanup: {error}");
        }
    }
}

fn run_child_with_deadline(
    mut command: std::process::Command,
    timeout: std::time::Duration,
) -> Result<(std::process::ExitStatus, String, String), String> {
    let (stdout, stdout_file) = RegistrationCapture::create()?;
    let (stderr, stderr_file) = RegistrationCapture::create()?;
    let spawned = command.stdout(stdout_file).stderr(stderr_file).spawn();
    // Release parent Stdio handles before captures are read or removed,
    // including on spawn failure (important for Windows file deletion).
    drop(command);
    let mut child = RegistrationChild {
        child: spawned.map_err(|error| format!("spawn registration child: {error}"))?,
        reaped_or_attempted: false,
    };
    let deadline = std::time::Instant::now() + timeout;
    loop {
        let failure = match child.child.try_wait() {
            Ok(Some(status)) => return Ok((status, stdout.read(), stderr.read())),
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(10));
                continue;
            }
            Ok(None) => format!(
                "registration child exceeded {}-second watchdog",
                timeout.as_secs()
            ),
            Err(error) => format!("registration child polling failed: {error}"),
        };
        // Timeout/poll failure remains primary, ahead of cleanup/output.
        let cleanup = child.stop_and_reap();
        return Err(format!(
            "{failure}; cleanup: {cleanup:?}\nstdout: {}\nstderr: {}",
            stdout.read(),
            stderr.read()
        ));
    }
}

/// Exercise real registration in an isolated, 60-second-bounded process.
/// File-backed output cannot block on full pipes or leave detached readers.
#[test]
fn live_thread_registration_tracks_cache_initialization_and_thread_exit() {
    let mut command = std::process::Command::new(std::env::current_exe().unwrap());
    command.env(CACHE_REGISTRATION_CHILD_ENV, "1").args([
        "--exact",
        &format!(
            "{}::live_thread_registration_child",
            module_path!().split_once("::").unwrap().1
        ),
        "--ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    let (status, stdout, stderr) =
        run_child_with_deadline(command, std::time::Duration::from_secs(60))
            .unwrap_or_else(|error| panic!("{error}"));
    assert!(status.success(), "{stdout}\n{stderr}");
    assert!(stdout.contains("1 passed; 0 failed"), "{stdout}");
    assert!(stdout.contains(CACHE_REGISTRATION_PROBE_MARKER), "{stdout}");
}

#[test]
#[ignore = "run by the isolated registration-counter parent test"]
fn live_thread_registration_child() {
    // --ignored/--include-ignored may select this in a parallel parent
    // harness. Only the parent's dedicated subprocess enables the probe.
    if std::env::var_os(CACHE_REGISTRATION_CHILD_ENV).as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return;
    }
    let baseline = InputCacheRegistrationProbe::live_threads();
    let ready = Arc::new(std::sync::Barrier::new(5));
    let release = Arc::new(std::sync::Barrier::new(5));
    let workers = (0..4)
        .map(|_| {
            let ready = ready.clone();
            let release = release.clone();
            std::thread::spawn(move || {
                InputCacheRegistrationProbe::initialize_current_thread();
                ready.wait();
                release.wait();
            })
        })
        .collect::<Vec<_>>();
    ready.wait();
    let initialized = InputCacheRegistrationProbe::live_threads();
    release.wait();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(initialized, baseline + 4);
    assert_eq!(InputCacheRegistrationProbe::live_threads(), baseline);
    println!("{CACHE_REGISTRATION_PROBE_MARKER}");
}
