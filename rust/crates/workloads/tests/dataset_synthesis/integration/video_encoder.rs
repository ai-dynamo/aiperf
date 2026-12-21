// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native encoder child-custody proof.

use std::{
    fs,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use aiperf_workloads::dataset::DatasetError;
use aiperf_workloads::dataset::synthesis::generator::NativeVideoGenerator;

/// Shared harness for the FFmpeg child-custody tests: write `body` as an
/// executable fake `ffmpeg` and return a Command for it, plumbed exactly
/// like the encoder's real invocation (the plumbing is what
/// `run_ffmpeg_encode` relies on).
#[cfg(unix)]
fn fake_ffmpeg_command(body: &str) -> (tempfile::TempDir, Command) {
    use std::os::unix::fs::PermissionsExt;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("ffmpeg");
    // Publish the stub atomically: a just-written script can transiently
    // refuse exec (ETXTBSY) on a loaded host while its writeback is in
    // flight; write to a sibling, flush, and rename so the exec'd path is
    // never mid-write.
    let staging = directory.path().join("ffmpeg.staging");
    {
        let mut file = fs::File::create(&staging).unwrap();
        use std::io::Write as _;
        file.write_all(format!("#!/bin/sh\n{body}\n").as_bytes())
            .unwrap();
        file.sync_all().unwrap();
    }
    fs::set_permissions(&staging, fs::Permissions::from_mode(0o755)).unwrap();
    fs::rename(&staging, &path).unwrap();
    let mut command = Command::new(&path);
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    (directory, command)
}

/// An encoder that fails before reading stdin breaks the frame-write
/// pipe; the harness must still wait on the child (no zombie) and return
/// the encoder's own stderr diagnostics.
#[cfg(unix)]
#[test]
fn encoder_exit_without_reading_stdin_preserves_its_stderr() {
    let (_dir, mut command) =
        fake_ffmpeg_command("echo 'fake encoder exploded: unsupported codec' >&2\nexit 3");
    // Larger than the pipe buffer so the write side actually observes
    // the broken pipe instead of completing into the kernel buffer.
    let frames = vec![7u8; 1 << 20];
    let error = NativeVideoGenerator::probe_encode(
        &mut command,
        &frames,
        Duration::from_secs(30),
        Duration::from_secs(5),
        "fake",
    )
    .expect_err("encoder failure must surface");
    let message = error.to_string();
    assert!(
        message.contains("fake encoder exploded"),
        "encoder stderr must survive the broken pipe: {message}"
    );
}

/// An encoder that fills its stderr pipe before consuming stdin must not
/// deadlock the frame write: stderr drains concurrently.
#[cfg(unix)]
#[test]
fn encoder_stderr_flood_does_not_deadlock_the_frame_write() {
    let (_dir, mut command) = fake_ffmpeg_command(
        "head -c 262144 /dev/zero | tr '\\000' 'e' >&2\ncat > /dev/null\nexit 0",
    );
    let frames = vec![7u8; 1 << 20];
    NativeVideoGenerator::probe_encode(
        &mut command,
        &frames,
        Duration::from_secs(30),
        Duration::from_secs(5),
        "fake",
    )
    .expect("a stderr flood must not deadlock the encode");
}

/// A wedged encoder is killed and reaped at the timeout instead of
/// blocking dataset generation forever.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn wedged_encoder_is_killed_and_reaped_at_the_timeout() {
    let (_dir, mut command) = fake_ffmpeg_command("exec sleep 3600");
    let started = Instant::now();
    let error = NativeVideoGenerator::probe_encode(
        &mut command,
        &[7u8; 16],
        Duration::from_secs(1),
        Duration::from_secs(5),
        "fake",
    )
    .expect_err("a wedged encoder must fail at the timeout");
    assert!(
        error.to_string().contains("exceeded"),
        "the timeout outcome must be identifiable: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(60),
        "the timeout bound must actually bound the call"
    );
}

/// Timeout cleanup kills a non-exec wrapper and encoder child as one group.
/// A shell wrapper can die while its child keeps inherited pipes open;
/// process-group termination closes those pipes. The script's `sleep`
/// stands in for the encoder, and the timeout bounds pipe-thread collection.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn wedged_non_exec_wrapper_is_group_killed_and_reaped() {
    let (_dir, mut command) = fake_ffmpeg_command("sleep 300 &\nwait");
    let started = Instant::now();
    let error = NativeVideoGenerator::probe_encode(
        &mut command,
        &[7u8; 16],
        Duration::from_secs(1),
        Duration::from_secs(5),
        "fake",
    )
    .expect_err("a wedged wrapper must fail at the timeout");
    assert!(
        error.to_string().contains("exceeded"),
        "the timeout outcome must be identifiable: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(60),
        "the group kill must close the wrapper's inherited pipes"
    );
}

/// A wrapper that backgrounds its encoder and exits successfully leaves
/// the pipes open past the direct child's exit; custody must fail closed
/// (bounded by the pipe grace) rather than report success while an
/// encoder still runs.
#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn wrapper_that_backgrounds_its_encoder_fails_closed() {
    let (_dir, mut command) = fake_ffmpeg_command("sleep 300 &\nexit 0");
    let started = Instant::now();
    let error = NativeVideoGenerator::probe_encode(
        &mut command,
        &[7u8; 16],
        Duration::from_secs(30),
        Duration::from_secs(1),
        "fake",
    )
    .expect_err("an encoder outliving its wrapper must fail custody");
    assert!(
        error.to_string().contains("custody"),
        "the custody lapse must be identifiable: {error}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(60),
        "the pipe grace must bound the collection"
    );
}

/// Spawn failure keeps the oracle's `RuntimeError` surface mapped to
/// `DatasetError::Io`.
#[cfg(unix)]
#[test]
fn missing_encoder_binary_maps_to_io_error() {
    let mut command = Command::new("/nonexistent/ffmpeg-missing");
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let error = NativeVideoGenerator::probe_encode(
        &mut command,
        &[7u8; 16],
        Duration::from_secs(1),
        Duration::from_secs(5),
        "fake",
    )
    .expect_err("a missing binary must fail");
    assert!(
        matches!(error, DatasetError::Io(_)),
        "spawn failure must stay DatasetError::Io: {error:?}"
    );
}
