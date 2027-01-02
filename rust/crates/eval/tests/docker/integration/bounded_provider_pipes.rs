// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Original bounded provider pumps over real Windows and Unix child pipes.

#[cfg(unix)]
use crate::docker_integration::process_fixture::write_executable_shim;
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
#[cfg(unix)]
use aiperf_core::clock::RealClock;
use aiperf_eval::docker::process_probe::docker_output_stream_bounded;
#[cfg(unix)]
use aiperf_eval::docker::process_probe::{
    docker_exec_command_bounded, docker_output_command_bounded, docker_output_stream_bounded_tail,
};
#[cfg(unix)]
use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::io;
#[cfg(unix)]
use std::process::Command;
use std::time::Duration;

#[cfg(unix)]
const MAX_DOCKER_ARCHIVE_BYTES: usize = 64 * 1024 * 1024;
#[cfg(unix)]
const MAX_DOCKER_COMMAND_OUTPUT_BYTES: usize = 1024 * 1024;

#[cfg(unix)]
#[test]
fn exhausted_or_cancelled_provider_calls_do_not_spawn_a_child() {
    let temporary = tempfile::tempdir().unwrap();
    let shim = temporary.path().join("provider-shim");
    let marker = temporary.path().join("launched");
    write_executable_shim(&shim, "#!/bin/sh\nprintf launched > \"$1\"\n");
    let cancelled = aiperf_core::clock::cancellation::RunCancellation::new();
    cancelled.cancel();
    for (deadline, cancellation) in [
        (Duration::ZERO, None),
        (Duration::from_secs(10), Some(&cancelled)),
    ] {
        let result = docker_output_stream_bounded(
            RealClock::new(),
            &[marker.to_str().unwrap().to_owned()],
            "fixture",
            EvalExecutionPhase::CollectionHook,
            deadline,
            &mut Vec::new(),
            128,
            shim.to_str().unwrap(),
            cancellation,
        );
        assert!(result.is_err());
        assert!(
            !marker.exists(),
            "rejected call must not launch its provider"
        );
    }
}

#[cfg(windows)]
#[test]
fn bounded_provider_output_reads_windows_anonymous_pipes() {
    let mut output = Vec::new();
    let (status, stderr) = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &["/C".to_owned(), "echo collected".to_owned()],
        "container",
        EvalExecutionPhase::Verifier,
        Duration::from_secs(5),
        &mut output,
        128,
        "cmd",
        None,
    )
    .expect("Windows child pipe collection must remain available");
    assert!(status.success());
    assert_eq!(String::from_utf8_lossy(&output).trim(), "collected");
    assert!(stderr.is_empty());

    let error = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &["/C".to_owned(), "echo collected".to_owned()],
        "container",
        EvalExecutionPhase::Verifier,
        Duration::from_secs(5),
        &mut Vec::new(),
        3,
        "cmd",
        None,
    )
    .expect_err("Windows pipe collection must enforce its byte cap");
    assert!(matches!(error, EvalExecutionError::BoundedOutputTooLarge));
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn bounded_provider_output_rejects_exited_parent_with_held_pipes() {
    let temporary = tempfile::tempdir().expect("create Docker shim root");
    let shim = temporary.path().join("docker-shim");
    write_executable_shim(&shim, "#!/bin/sh\nprintf partial\nsleep 60 &\nexit 0\n");
    let mut output = Vec::new();
    let start = std::time::Instant::now();
    let error = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &[
            "cp".to_owned(),
            "container:/logs/verifier/reward.json".to_owned(),
            "-".to_owned(),
        ],
        "container",
        EvalExecutionPhase::Verifier,
        // The held-pipe fence fires two seconds after the parent exits; the
        // deadline must leave that fence reachable under shared-host
        // scheduling delay, and the variant assertion proves the fence (not
        // the deadline) is what fired.
        Duration::from_secs(15),
        &mut output,
        MAX_DOCKER_ARCHIVE_BYTES,
        shim.to_str().expect("UTF-8 shim path"),
        None,
    )
    .expect_err(
        "a successful parent with incomplete inherited pipes cannot authorize a partial archive",
    );
    assert!(
        matches!(error, EvalExecutionError::ProcessFailure(_)),
        "expected the held-pipe ProcessFailure fence, got {error:?}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(12),
        "held Docker pipes must fail at the two-second fence, not ride the deadline: {:?}",
        start.elapsed()
    );
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn bounded_provider_output_observes_operator_cancellation() {
    let temporary = tempfile::tempdir().expect("create Docker shim root");
    let shim = temporary.path().join("docker-shim");
    write_executable_shim(&shim, "#!/bin/sh\nsleep 60\n");
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();

    // Pre-fired: the pump refuses without spawning a provider child.
    let mut output = Vec::new();
    let start = std::time::Instant::now();
    cancellation.cancel();
    let error = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &["build".to_owned()],
        "container",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(30),
        &mut output,
        128,
        shim.to_str().expect("UTF-8 shim path"),
        Some(&cancellation),
    )
    .expect_err("a pre-fired shutdown cancels the pump before the deadline");
    assert!(
        matches!(error, EvalExecutionError::Cancelled),
        "expected Cancelled, got {error:?}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "a pre-fired shutdown must not ride the deadline: {:?}",
        start.elapsed()
    );

    // Fired mid-wait: the poll loop observes the latch within one poll slice.
    let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
    let signal = cancellation.clone();
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(200));
        signal.cancel();
    });
    let start = std::time::Instant::now();
    let error = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &["build".to_owned()],
        "container",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(30),
        &mut Vec::new(),
        128,
        shim.to_str().expect("UTF-8 shim path"),
        Some(&cancellation),
    )
    .expect_err("a mid-wait shutdown cancels the pump");
    assert!(
        matches!(error, EvalExecutionError::Cancelled),
        "expected Cancelled, got {error:?}"
    );
    assert!(
        start.elapsed() < Duration::from_secs(10),
        "a mid-wait shutdown must be observed within a poll slice: {:?}",
        start.elapsed()
    );
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn docker_exec_settles_by_its_deadline_while_a_descendant_holds_stderr() {
    let temporary = tempfile::tempdir().expect("create Docker shim root");
    let shim = temporary.path().join("docker-shim");
    // The client reports a diagnostic and exits with the requested status
    // while a descendant keeps the inherited stderr open for a minute.
    write_executable_shim(
        &shim,
        "#!/bin/sh\nprintf 'exec refused\\n' >&2\nsleep 60 &\nexit \"$1\"\n",
    );
    let deadline = Duration::from_secs(5);
    for code in ["0", "23"] {
        let mut command = Command::new(&shim);
        command.arg(code);
        let start = std::time::Instant::now();
        let result = docker_exec_command_bounded(
            aiperf_core::clock::RealClock::new(),
            command,
            "exec-fixture",
            "run planned Docker phase",
            EvalExecutionPhase::Agent,
            deadline,
            &BTreeMap::new(),
        );
        // A stderr reader joined until EOF would ride the descendant's
        // 60-second sleep; the margin tolerates shared-host scheduling delay.
        assert!(
            start.elapsed() < deadline + Duration::from_secs(5),
            "a descendant holding stderr must not hold docker exec past its deadline: {:?}",
            start.elapsed()
        );
        if code == "0" {
            assert!(
                result.is_ok(),
                "a successful client must succeed: {result:?}"
            );
            continue;
        }
        let message = result
            .expect_err("a failed client must fail its exec")
            .to_string();
        assert!(message.contains("docker exec (agent"), "{message}");
        assert!(message.contains("status=exit status: 23"), "{message}");
        // The still-open stream cannot be redacted whole, so it is withheld.
        assert!(message.contains("<withheld:"), "{message}");
    }
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn docker_exec_drains_sustained_stderr_without_poll_throttling() {
    let temporary = tempfile::tempdir().expect("create Docker shim root");
    let fixture = format!("exec-throughput-fixture-{}", std::process::id());
    let run = |name: &str, script: &str| {
        let shim = temporary.path().join(name);
        write_executable_shim(&shim, script);
        let start = std::time::Instant::now();
        let result = docker_exec_command_bounded(
            aiperf_core::clock::RealClock::new(),
            Command::new(&shim),
            &fixture,
            "run planned Docker phase",
            EvalExecutionPhase::Agent,
            Duration::from_secs(30),
            &BTreeMap::new(),
        );
        (start.elapsed(), result)
    };

    let (null_elapsed, null_result) = run(
        "null-output-shim",
        "#!/bin/sh\ndd if=/dev/zero bs=1M count=256 >/dev/null\nexit 0\n",
    );
    assert!(
        null_result.is_ok(),
        "the /dev/null comparison must succeed: {null_result:?}"
    );
    let (stderr_elapsed, stderr_result) = run(
        "sustained-stderr-shim",
        "#!/bin/sh\ndd if=/dev/zero bs=1M count=256 >&2\nexit 0\n",
    );
    assert!(
        stderr_result.is_ok(),
        "256 MiB of healthy stderr must not time out: {stderr_result:?}"
    );
    eprintln!("exec throughput comparison: /dev/null={null_elapsed:?}, stderr={stderr_elapsed:?}");
    assert!(
        stderr_elapsed <= null_elapsed + Duration::from_secs(2),
        "sustained stderr was poll-throttled: /dev/null={null_elapsed:?}, stderr={stderr_elapsed:?}"
    );
}

#[cfg(unix)]
#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn bounded_archive_and_compose_lookup_stop_descendant_held_pipes() {
    let temporary = tempfile::tempdir().expect("create Docker shim root");
    let shim = temporary.path().join("docker-shim");
    write_executable_shim(
        &shim,
        "#!/bin/sh\nprintf partial\nprintf 'diagnostic\\n' >&2\nsleep 60 &\nwait\n",
    );
    let clock = aiperf_core::clock::RealClock::new();
    for (arguments, maximum) in [
        (
            vec![
                "cp".to_owned(),
                "container:/logs/verifier/reward.json".to_owned(),
                "-".to_owned(),
            ],
            MAX_DOCKER_ARCHIVE_BYTES,
        ),
        (
            vec![
                "container".to_owned(),
                "ls".to_owned(),
                "--quiet".to_owned(),
            ],
            MAX_DOCKER_COMMAND_OUTPUT_BYTES,
        ),
    ] {
        let start = std::time::Instant::now();
        let mut output = Vec::new();
        let error = docker_output_stream_bounded(
            clock.clone(),
            &arguments,
            "container",
            EvalExecutionPhase::Verifier,
            Duration::from_millis(100),
            &mut output,
            maximum,
            shim.to_str().expect("UTF-8 shim path"),
            None,
        )
        .expect_err("descendant-held pipes cannot complete provider control");
        assert!(
            matches!(error, EvalExecutionError::Timeout { .. }),
            "expected the deadline Timeout, got {error:?}"
        );
        // The floor: a shutdown that blocked on the held pipes would wait out
        // the shim's 60-second sleep; anything well under that still proves
        // the group kill, tolerant of shared-host kill/reap delay.
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "inherited Docker pipes must not block shutdown toward the shim's 60s sleep: {:?}",
            start.elapsed()
        );
    }
}

#[cfg(unix)]
#[test]
fn bounded_archive_drains_large_ready_output_before_ten_second_deadline() {
    let temporary = tempfile::tempdir().expect("create fast Docker shim root");
    let shim = temporary.path().join("docker-shim");
    write_executable_shim(
        &shim,
        "#!/bin/sh\nexec dd if=/dev/zero bs=1048576 count=12 2>/dev/null\n",
    );
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_stream_bounded(
        aiperf_core::clock::RealClock::new(),
        &[
            "cp".to_owned(),
            "container:/artifact".to_owned(),
            "-".to_owned(),
        ],
        "container",
        EvalExecutionPhase::Verifier,
        Duration::from_secs(10),
        &mut output,
        MAX_DOCKER_ARCHIVE_BYTES,
        shim.to_str().expect("UTF-8 shim path"),
        None,
    )
    .expect("ready output must not consume the deadline in sleeps");
    assert!(status.success());
    assert!(diagnostic.is_empty());
    assert_eq!(output.len(), 12 * 1024 * 1024);
}

#[cfg(unix)]
#[test]
fn tail_retaining_pump_keeps_the_late_failure_lines() {
    let temporary = tempfile::tempdir().expect("create fast Docker shim root");
    let shim = temporary.path().join("docker-shim");
    // The tail cut lands inside the noise AFTER redaction of the complete
    // capture, so the trailing failure line is retained under the marker.
    write_executable_shim(
        &shim,
        "#!/bin/sh\ni=0; while [ \"$i\" -lt 600 ]; do printf 12345678 >&2; i=$((i+1)); done; printf '\\nlate-failure-line\\n' >&2; exit 3\n",
    );
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_stream_bounded_tail(
        RealClock::new(),
        &["build".to_owned(), "--quiet".to_owned()],
        "fixture build",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(15),
        &mut output,
        96,
        shim.to_str().expect("UTF-8 shim path"),
        None,
    )
    .expect("bounded tail pump completes");
    assert_eq!(status.code(), Some(3));
    assert!(diagnostic.len() <= 4096, "{} bytes", diagnostic.len());
    assert!(diagnostic.starts_with(b"<truncated>\n"));
    assert!(
        diagnostic.ends_with(b"late-failure-line\n"),
        "the build failure summary survives at the tail: {:?}",
        String::from_utf8_lossy(&diagnostic[..diagnostic.len().min(64)])
    );
}

#[cfg(unix)]
#[test]
fn tail_retaining_pump_never_retains_a_secret_orphaned_from_its_field_name() {
    let temporary = tempfile::tempdir().expect("create fast Docker shim root");
    let shim = temporary.path().join("docker-shim");
    // `Authorization: Bearer ` and its value span MULTIPLE reads (the padding
    // exceeds the 8 KiB pipe buffer): the capture retains the complete stream,
    // so finalization redacts the credential value with its field-name context
    // intact — the canary never reaches the diagnostic, orphaned or not.
    write_executable_shim(
        &shim,
        "#!/bin/sh\nprintf 'Authorization: Bearer ' >&2; i=0; while [ \"$i\" -lt 1100 ]; do printf 12345678 >&2; i=$((i+1)); done; printf 'PRIVATE-CANARY-VALUE\\nlate-failure-line\\n' >&2; exit 3\n",
    );
    let mut output = Vec::new();
    let (status, diagnostic) = docker_output_stream_bounded_tail(
        RealClock::new(),
        &["build".to_owned(), "--quiet".to_owned()],
        "fixture build",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(15),
        &mut output,
        96,
        shim.to_str().expect("UTF-8 shim path"),
        None,
    )
    .expect("bounded tail pump completes");
    assert_eq!(status.code(), Some(3));
    let text = String::from_utf8_lossy(&diagnostic);
    assert!(!text.contains("PRIVATE-CANARY-VALUE"));
    // The whole-header value mask is fail-closed (redact.rs: ambiguous header
    // continuations are consumed): the credential, its padding and the
    // unrecognized trailing line are all masked; the header name survives.
    // Benign-stream tail retention is proven by the late-failure-line test
    // above.
    assert!(text.contains("Authorization:"));
    assert!(!text.contains("late-failure-line"));
}

#[cfg(unix)]
#[test]
fn bounded_command_retains_complete_private_stderr_beyond_diagnostic_prefix() {
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "i=0; while [ \"$i\" -lt 8192 ]; do printf 12345678 >&2; i=$((i+1)); done; printf '\\ncomplete-marker\\n' >&2; printf output"]);
    let mut output = Vec::new();
    let mut private = tempfile::tempfile().unwrap();
    let (status, prefix) = docker_output_command_bounded(
        RealClock::new(),
        command,
        "fixture",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(15),
        &mut output,
        128,
        &mut private,
        1 << 20,
        None,
    )
    .unwrap();
    assert!(status.success());
    assert_eq!(output, b"output");
    assert_eq!(prefix.len(), 4096);
    assert!(
        !prefix
            .windows(b"complete-marker".len())
            .any(|bytes| bytes == b"complete-marker")
    );
    std::io::Seek::rewind(&mut private).unwrap();
    let mut retained = Vec::new();
    std::io::Read::read_to_end(&mut private, &mut retained).unwrap();
    let mut expected = b"12345678".repeat(8192);
    expected.extend_from_slice(b"\ncomplete-marker\n");
    assert_eq!(retained, expected);
}

#[cfg(unix)]
#[test]
fn bounded_command_drains_both_large_streams_and_retains_nonzero_status() {
    for code in [0, 17] {
        let mut command = Command::new("/bin/sh");
        command.args(["-c", &format!("i=0; while [ \"$i\" -lt 16384 ]; do printf 12345678; printf 87654321 >&2; i=$((i+1)); done; exit {code}")]);
        let mut output = Vec::new();
        let mut stderr = Vec::new();
        let (status, prefix) = docker_output_command_bounded(
            RealClock::new(),
            command,
            "fixture",
            EvalExecutionPhase::CollectionHook,
            Duration::from_secs(15),
            &mut output,
            1 << 20,
            &mut stderr,
            1 << 20,
            None,
        )
        .unwrap();
        assert_eq!(status.code(), Some(code));
        assert_eq!(output, b"12345678".repeat(16384));
        assert_eq!(stderr, b"87654321".repeat(16384));
        assert_eq!(prefix.len(), 4096);
    }
}

#[cfg(target_os = "linux")]
fn assert_bounded_child_was_reaped(marker: &std::path::Path) {
    let original = std::fs::read_to_string(marker).unwrap();
    let pid = original.split_ascii_whitespace().next().unwrap();
    let start = |stat: &str| {
        stat.rsplit_once(") ")
            .unwrap()
            .1
            .split_ascii_whitespace()
            .nth(19)
            .unwrap()
            .to_owned()
    };
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(current) => assert_ne!(
            start(&original),
            start(&current),
            "the exact owned child must be reaped"
        ),
        Err(error) => assert!(
            error.kind() == io::ErrorKind::NotFound || error.raw_os_error() == Some(libc::ESRCH),
            "the child disappearance must be observed, not an unavailable read: {error:?}"
        ),
    }
}

#[cfg(target_os = "linux")]
#[test]
fn either_bounded_stream_overflow_stops_and_reaps_the_provider() {
    for stderr_overflow in [false, true] {
        let temporary = tempfile::tempdir().unwrap();
        let marker = temporary.path().join("child-stat");
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "read -r stat < /proc/$$/stat; printf '%s\\n' \"$stat\" > \"$1\"; i=0; while [ \"$i\" -lt 8192 ]; do printf 12345678; printf 87654321 >&2; i=$((i+1)); done; sleep 60", "fixture"]).arg(&marker);
        let mut output = Vec::new();
        let mut stderr = Vec::new();
        let error = docker_output_command_bounded(
            RealClock::new(),
            command,
            "fixture",
            EvalExecutionPhase::CollectionHook,
            Duration::from_secs(15),
            &mut output,
            if stderr_overflow { 1 << 20 } else { 128 },
            &mut stderr,
            if stderr_overflow { 128 } else { 1 << 20 },
            None,
        )
        .unwrap_err();
        assert!(matches!(error, EvalExecutionError::BoundedOutputTooLarge));
        assert_bounded_child_was_reaped(&marker);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn private_stderr_write_failure_is_redacted_and_reaps_the_provider() {
    struct Refuse;
    impl std::io::Write for Refuse {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("private-writer-canary"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let temporary = tempfile::tempdir().unwrap();
    let marker = temporary.path().join("child-stat");
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "read -r stat < /proc/$$/stat; printf '%s\\n' \"$stat\" > \"$1\"; printf private-bytes >&2; sleep 60", "fixture"]).arg(&marker);
    let error = docker_output_command_bounded(
        RealClock::new(),
        command,
        "fixture",
        EvalExecutionPhase::CollectionHook,
        Duration::from_secs(15),
        &mut Vec::new(),
        1 << 20,
        &mut Refuse,
        1 << 20,
        None,
    )
    .unwrap_err();
    assert!(matches!(error, EvalExecutionError::ArtifactCollection(_)));
    assert!(!format!("{error:?}").contains("canary"));
    assert_bounded_child_was_reaped(&marker);
}
