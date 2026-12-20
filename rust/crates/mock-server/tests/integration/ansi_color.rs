// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The mock server's tracing output carries ANSI escapes only on an
//! interactive stdout — a piped log stays plain, `CLICOLOR_FORCE` forces
//! color on even off a TTY, and `NO_COLOR` (non-empty) otherwise disables
//! color and outranks `CLICOLOR_FORCE`, matching `anstream` and the shared
//! policy. The shared policy also suppresses color for `CLICOLOR=0` and
//! `TERM=dumb`, but this piped harness does not prove those TTY rules: plain
//! non-TTY output masks them. Their current regression coverage is
//! library-level only in `src/terminal.rs`, not a binary-under-PTY test.

use std::io::Read;
use std::process::{Command, Stdio};
use std::thread::sleep;
use std::time::{Duration, Instant};

/// Spawn the mock server with piped stdout, capture through the `Listening`
/// startup line (or process exit), and reap it.
fn capture_startup_stdout(extra_env: &[(&str, &str)]) -> Vec<u8> {
    let mut command = Command::new(crate::binary::mock_server_bin());
    command
        .args(["--port", "0", "--no-tokenizer", "--fast"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        // The host environment (CI often sets these) must not leak in. An
        // ambient `AIPERF_MOCK_LOG=warn`/`off` would suppress the INFO
        // `Listening` marker and fail the capture with an unrelated timeout.
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("CLICOLOR")
        .env_remove("TERM")
        .env_remove("AIPERF_MOCK_LOG");
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("spawn aiperf-mock-server");
    let mut stdout = child.stdout.take().expect("piped stdout");

    // Read on a thread so a wedged server can be killed from here, closing
    // the pipe and unblocking the reader.
    let reader = std::thread::spawn(move || {
        let mut captured = Vec::new();
        let mut buf = [0u8; 4096];
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    captured.extend_from_slice(&buf[..n]);
                    if captured.windows(9).any(|window| window == b"Listening") {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
        captured
    });
    let deadline = Instant::now() + Duration::from_secs(30);
    let captured = loop {
        if reader.is_finished() {
            break reader.join().expect("stdout reader");
        }
        if Instant::now() >= deadline {
            // Reap before panicking: an orphaned server would outlive the
            // test while the detached reader leaks against a dead pipe.
            let _ = child.kill();
            let _ = child.wait();
            let _ = reader.join();
            panic!("mock server did not log its Listening startup line within 30s");
        }
        sleep(Duration::from_millis(25));
    };
    let _ = child.kill();
    let _ = child.wait();
    captured
}

fn has_ansi_escape(bytes: &[u8]) -> bool {
    bytes.windows(2).any(|window| window == b"\x1b[")
}

#[test]
fn piped_stdout_has_no_ansi_escapes() {
    let captured = capture_startup_stdout(&[]);
    let text = String::from_utf8_lossy(&captured);
    assert!(captured.windows(9).any(|w| w == b"Listening"), "{text}");
    assert!(
        !has_ansi_escape(&captured),
        "piped output must be plain text:\n{text}"
    );
}

#[test]
fn clicolor_force_and_no_color_follow_the_cli_precedence() {
    // Shared owner: aiperf_core::terminal::color::should_use_color. This case pins
    // non-empty NO_COLOR ahead of CLICOLOR_FORCE; the harness clears the other
    // overrides.
    let captured = capture_startup_stdout(&[("CLICOLOR_FORCE", "1")]);
    let text = String::from_utf8_lossy(&captured);
    assert!(captured.windows(9).any(|w| w == b"Listening"), "{text}");
    assert!(
        has_ansi_escape(&captured),
        "CLICOLOR_FORCE must restore ANSI on a pipe:\n{text}"
    );

    let captured = capture_startup_stdout(&[("CLICOLOR_FORCE", "1"), ("NO_COLOR", "1")]);
    let text = String::from_utf8_lossy(&captured);
    assert!(captured.windows(9).any(|w| w == b"Listening"), "{text}");
    assert!(
        !has_ansi_escape(&captured),
        "NO_COLOR outranks CLICOLOR_FORCE, matching the CLI and anstream:\n{text}"
    );
}

#[test]
fn empty_no_color_is_not_a_refusal() {
    // A set-but-empty `NO_COLOR` is not a refusal: no-color.org and
    // `anstyle_query::no_color()` both require a non-empty value, and the
    // shared `aiperf_core::terminal::color::should_use_color` matches. Kept separate
    // from the precedence test so that test pins ordering alone.
    let captured = capture_startup_stdout(&[("CLICOLOR_FORCE", "1"), ("NO_COLOR", "")]);
    let text = String::from_utf8_lossy(&captured);
    assert!(captured.windows(9).any(|w| w == b"Listening"), "{text}");
    assert!(
        has_ansi_escape(&captured),
        "an empty NO_COLOR must leave CLICOLOR_FORCE in charge:\n{text}"
    );
}
