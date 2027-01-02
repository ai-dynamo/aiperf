// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-process resource proof for the LiveCodeBench executor: the wall
//! deadline covers a blocked request write and timeout cleanup reaps the judge.
//!
//! The executor reads its wall ceiling once per process, so the test re-runs
//! itself in a child process with a short ceiling under an outer `timeout`
//! watchdog. The watchdog only turns a regression hang into a bounded failure;
//! no elapsed time is asserted.

use std::path::{Path, PathBuf};

use aiperf_results::accuracy::graders::{
    ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV, BubblewrapPythonExecutor, CodeExecutionRequest,
    CodeExecutor, CodeTestCase,
};
use serde_json::Value;

const CHILD_ENV: &str = "AIPERF_LCB_STDIN_DEADLINE_TEST_CHILD";
const FIXTURE_DIR_ENV: &str = "AIPERF_LCB_STDIN_DEADLINE_TEST_FIXTURE_DIR";

fn fixture_pid_file(fixture_dir: &Path) -> PathBuf {
    fixture_dir.join("nonreading-prlimit.pid")
}

fn install_nonreading_child(fixture_dir: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;

    let executable = fixture_dir.join("nonreading-prlimit");
    std::fs::write(
        &executable,
        "#!/bin/sh\nprintf '%s\\n' \"$$\" > \"$0.pid\"\nexec /bin/sleep 3600\n",
    )
    .unwrap();
    std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();
    executable
}

/// The wall deadline must include the request write, and timeout cleanup
/// must reap the direct child before returning. The fixture ignores every
/// production argument and never reads stdin, so the large request blocks
/// in `write_all` on the unfixed path.
#[tokio::test]
async fn stdin_write_deadline_covers_large_input_and_reaps_nonreading_child() {
    const TEST_NAME: &str = concat!(
        module_path!(),
        "::stdin_write_deadline_covers_large_input_and_reaps_nonreading_child"
    );

    if std::env::var_os(CHILD_ENV).is_none() {
        let fixture_dir = tempfile::tempdir().unwrap();
        // The executor owns its direct child (kill_on_drop plus explicit
        // kill/reap on write/wait failure). The fixture execs sleep without
        // forking or escaping the process group, so GNU timeout's owned group
        // covers watchdog expiry. It does not clean arbitrary early-exit
        // orphans: ordinary failure relies on that direct-child ownership.
        // Never signal the PID file after the executor may have reaped it;
        // that number can already belong to an unrelated process.
        let test_name = TEST_NAME.split_once("::").unwrap().1;
        let output = std::process::Command::new("/usr/bin/timeout")
            .args(["--kill-after=1s", "15s"])
            .arg(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture", "--test-threads=1"])
            .env(CHILD_ENV, "1")
            .env(FIXTURE_DIR_ENV, fixture_dir.path())
            .env(ACCURACY_LCB_GRADE_TIMEOUT_MAX_S_ENV, "2")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success() && stdout.contains("test result: ok. 1 passed;"),
            "the LCB wall deadline must cover a blocked stdin write and reap the child; \
             isolated test failed with {}:\nstdout:\n{stdout}\nstderr:\n{stderr}",
            output.status
        );
        return;
    }

    let fixture_dir = PathBuf::from(std::env::var_os(FIXTURE_DIR_ENV).unwrap());
    let executable = install_nonreading_child(&fixture_dir);
    let pid_file = fixture_pid_file(&fixture_dir);
    // `check_available` requires all three paths. Only the outer judge's
    // prlimit position executes this fixture; the candidate's production
    // bubblewrap argv and its clearenv/private-workdir policy are untouched.
    let executor = BubblewrapPythonExecutor::new().with_tool_paths(
        executable.clone(),
        executable.clone(),
        executable,
    );
    let request = CodeExecutionRequest {
        code: "x".repeat(16 * 1024 * 1024),
        cases: vec![CodeTestCase {
            input: Value::String(String::new()),
            output: Value::String(String::new()),
        }],
        fn_name: None,
    };

    let error = executor
        .execute(&request)
        .await
        .expect_err("a nonreading child must hit the wall timeout");
    assert!(
        error.to_string().contains("wall timeout"),
        "unexpected executor error: {error}"
    );

    let pid = std::fs::read_to_string(&pid_file)
        .expect("the nonreading fixture must publish its PID")
        .trim()
        .parse::<libc::pid_t>()
        .unwrap();
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => panic!("timed-out child was not reaped before execute returned: {stat}"),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!("checking timed-out child reap state: {error}"),
    }
}
