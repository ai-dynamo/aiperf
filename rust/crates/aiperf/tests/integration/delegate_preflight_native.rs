// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native interpreter watchdog and process-group controls.

use aiperf::delegate::integration_support::run_preflight_probe;

#[path = "../support/delegate_fixture.rs"]
mod delegate_fixture;
use delegate_fixture::{temp_test_dir, write_executable_script};

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn preflight_probe_times_out_kills_and_reaps() {
    // A wedged interpreter must not stall the CLI: the bounded probe
    // kills the child and returns an actionable error promptly.
    let dir = temp_test_dir("probe-timeout");
    #[cfg(unix)]
    let (path, script) = (dir.join("wedged-python"), "#!/bin/sh\nsleep 120\n");
    #[cfg(windows)]
    let (path, script) = (
        dir.join("wedged-python.cmd"),
        "@echo off\r\n:wedged\r\ngoto wedged\r\n",
    );
    write_executable_script(&path, script);
    let started = std::time::Instant::now();
    let error =
        run_preflight_probe(&path, "ignored", std::time::Duration::from_millis(300)).unwrap_err();
    let elapsed = started.elapsed();
    let message = error.to_string();
    assert!(
        message.contains("did not finish within"),
        "unexpected error: {message}"
    );
    assert!(message.contains("AIPERF_PYTHON"));
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "bounded probe returned after {elapsed:?}, kill/reap suspected broken"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn preflight_probe_timeout_kills_the_whole_process_group() {
    // A wedged interpreter that spawned a child of its own must not
    // strand that grandchild: the probe leads its own process group and
    // the timeout SIGKILLs the group.
    let dir = temp_test_dir("probe-group-kill");
    let path = dir.join("spawning-python");
    write_executable_script(
        &path,
        "#!/bin/sh\nsleep 120 &\necho $! > \"$(dirname \"$0\")/grandchild.pid\"\nwait\n",
    );
    let error =
        run_preflight_probe(&path, "ignored", std::time::Duration::from_millis(300)).unwrap_err();
    assert!(
        error.to_string().contains("did not finish within"),
        "unexpected error: {error}"
    );
    let grandchild_pid = std::fs::read_to_string(dir.join("grandchild.pid"))
        .expect("the wedged probe spawned its grandchild");
    let grandchild_pid = grandchild_pid.trim();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while std::path::Path::new(&format!("/proc/{grandchild_pid}")).exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "grandchild {grandchild_pid} survived the probe's process-group kill"
        );
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
    std::fs::remove_dir_all(&dir).ok();
}
