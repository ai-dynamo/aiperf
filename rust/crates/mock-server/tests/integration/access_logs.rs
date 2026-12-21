// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The real binary refuses an unknown `--log-level` /
//! `MOCK_SERVER_LOG_LEVEL` at parse time, and `--access-logs` emits one line
//! per served request through the production `init_tracing`/`EnvFilter` chain.
//!
//! These spawn the real `aiperf-mock-server` binary and inspect its stderr and
//! stdout, so they cover what the unit tests cannot: argument parsing as the
//! process sees it, and log emission through the same subscriber the deployed
//! server installs.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use crate::announced::{AnnouncedServer, SharedLog};

/// The mock server binary under test.
fn bin() -> std::path::PathBuf {
    crate::binary::mock_server_bin()
}

/// Run the binary to completion with a clean logging environment.
fn run(args: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut command = Command::new(bin());
    command
        .args(args)
        .stdin(Stdio::null())
        // Ambient values would change the outcome under test.
        .env_remove("AIPERF_MOCK_LOG")
        .env_remove("MOCK_SERVER_LOG_LEVEL")
        .env_remove("MOCK_SERVER_ACCESS_LOGS");
    for (key, value) in env {
        command.env(key, value);
    }
    command.output().expect("run aiperf-mock-server")
}

#[test]
fn unknown_log_level_flag_is_refused_on_stderr() {
    let output = run(
        &["--log-level", "bogus", "--port", "0", "--no-tokenizer"],
        &[],
    );
    assert!(
        !output.status.success(),
        "an unknown --log-level must fail the run"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("bogus"), "{stderr}");
    assert!(stderr.contains("possible values"), "{stderr}");
    for accepted in ["trace", "debug", "info", "warning", "error", "critical"] {
        assert!(stderr.contains(accepted), "{stderr}");
    }
}

#[test]
fn unknown_log_level_env_var_is_refused_on_stderr() {
    let output = run(
        &["--port", "0", "--no-tokenizer"],
        &[("MOCK_SERVER_LOG_LEVEL", "bogus")],
    );
    assert!(
        !output.status.success(),
        "an unknown MOCK_SERVER_LOG_LEVEL must fail the run"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("bogus"), "{stderr}");
    assert!(stderr.contains("possible values"), "{stderr}");
}

/// Spawn the server on a port it binds and announces itself, with a clean
/// logging environment: ambient values would change the outcome under test.
fn spawn_server(extra_args: &[&str]) -> (AnnouncedServer, SharedLog) {
    let mut command = Command::new(bin());
    command
        .args(["--host", "127.0.0.1", "--port", "0", "--no-tokenizer"])
        .args(extra_args)
        .env_remove("AIPERF_MOCK_LOG")
        .env_remove("MOCK_SERVER_LOG_LEVEL")
        .env_remove("MOCK_SERVER_ACCESS_LOGS")
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR_FORCE");
    let server = AnnouncedServer::spawn_command(command);
    let log = server.log();
    (server, log)
}

/// Poll the captured output for `needle`, returning the whole log on success.
fn wait_for(log: &SharedLog, needle: &str, timeout: Duration) -> String {
    let deadline = Instant::now() + timeout;
    loop {
        let captured = log.lock().expect("log buffer").clone();
        if captured.contains(needle) {
            return captured;
        }
        assert!(
            Instant::now() < deadline,
            "output never contained {needle:?} within {timeout:?}: {captured}"
        );
        thread::sleep(Duration::from_millis(25));
    }
}

/// One `GET /health` round trip against a freshly spawned server.
fn get_health(server: &AnnouncedServer) {
    let mut conn = TcpStream::connect(server.addr()).expect("connect to announced server");
    conn.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        .expect("write request");
    let mut response = Vec::new();
    let _ = conn.read_to_end(&mut response);
    assert!(
        String::from_utf8_lossy(&response).starts_with("HTTP/1.1 200"),
        "{}",
        String::from_utf8_lossy(&response)
    );
}

#[test]
fn access_logs_emit_a_line_per_request_on_stdout() {
    let (server, log) = spawn_server(&["--access-logs"]);
    get_health(&server);

    let captured = wait_for(&log, "path=/health", Duration::from_secs(30));
    assert!(captured.contains("method=GET"), "{captured}");
    assert!(captured.contains("status=200"), "{captured}");
}

#[test]
fn access_logs_are_silent_without_the_flag() {
    let (server, log) = spawn_server(&[]);
    get_health(&server);

    // Give the middleware a chance to emit before asserting its silence.
    thread::sleep(Duration::from_millis(250));
    let captured = log.lock().expect("log buffer").clone();
    assert!(!captured.contains("path=/health"), "{captured}");
}

/// The bound-address announcement is a startup contract, not an INFO log: a
/// quieter log level still lets a caller learn the kernel-assigned port.
#[test]
fn listening_announcement_survives_a_quiet_log_level() {
    for engine in [&[][..], &["--blocking", "--workers", "1"][..]] {
        let mut args = vec!["--log-level", "warning"];
        args.extend_from_slice(engine);
        let (server, log) = spawn_server(&args);
        get_health(&server);
        let captured = log.lock().expect("log buffer").clone();
        assert!(
            !captured.contains(" INFO "),
            "{engine:?}: INFO logging was not suppressed: {captured}"
        );
    }
}
