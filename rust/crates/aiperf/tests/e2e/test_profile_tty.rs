// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise independent public-profile output streams through real terminals.

#[cfg(unix)]
use crate::common::*;
#[cfg(unix)]
use std::io::Read;
#[cfg(unix)]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(unix)]
use std::process::{Command, ExitStatus, Stdio};
#[cfg(unix)]
use std::time::{Duration, Instant};

/// Empty and non-empty NO_COLOR values must differ on the actual diagnostic
/// stream, not merely in the color predicate's unit tests.
#[cfg(unix)]
#[test]
fn config_validate_pty_honors_empty_and_nonempty_no_color() {
    let directory = tempfile::tempdir().expect("config color fixture directory");
    let path = directory.path().join("invalid.yaml");
    std::fs::write(&path, "schemaVersion: '2.0'\nbenchmark: {}\n").expect("write invalid config");
    for (no_color, colored) in [("", true), ("1", false)] {
        let run = crate::pty::PtyRun::spawn_with_env(
            &format!("config validate {}", path.display()),
            &[
                ("NO_COLOR", no_color),
                ("CLICOLOR_FORCE", ""),
                ("CLICOLOR", "1"),
            ],
        );
        let (code, output) = run.finish();
        assert_eq!(code, Some(1), "{output}");
        assert!(output.contains("aiperf: config invalid"), "{output}");
        assert_eq!(
            output.contains("\x1b[1;31maiperf: config invalid\x1b[0m"),
            colored,
            "NO_COLOR={no_color:?}: {output}"
        );
        if !colored {
            assert!(!output.contains("\x1b["), "{output}");
        }
    }
}

/// Linux creates both PTY descriptors atomically CLOEXEC: another test's
/// concurrent fork cannot retain the slave between openpty and fcntl. On other
/// Unix hosts protect openpty's descriptors immediately; bounded nonblocking
/// capture below never waits for an inherited slave's EOF on any platform.
#[cfg(unix)]
fn terminal_pair() -> (std::fs::File, std::fs::File) {
    #[cfg(target_os = "linux")]
    let (master, slave) = {
        use std::os::unix::fs::OpenOptionsExt;
        // SAFETY: the returned descriptor is checked and taken into File once.
        let fd = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC) };
        assert!(fd >= 0, "posix_openpt: {}", std::io::Error::last_os_error());
        let master = unsafe { std::fs::File::from_raw_fd(fd) };
        // SAFETY: master is a live PTY descriptor; the output buffer is valid.
        assert_eq!(unsafe { libc::grantpt(fd) }, 0);
        assert_eq!(unsafe { libc::unlockpt(fd) }, 0);
        let mut name = [0 as libc::c_char; 256];
        assert_eq!(
            unsafe { libc::ptsname_r(fd, name.as_mut_ptr(), name.len()) },
            0
        );
        let name = unsafe { std::ffi::CStr::from_ptr(name.as_ptr()) };
        let slave = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NOCTTY | libc::O_CLOEXEC)
            .open(std::path::Path::new(name.to_str().expect("PTY path")))
            .expect("open PTY slave");
        (master, slave)
    };
    #[cfg(not(target_os = "linux"))]
    let (master, slave) = {
        let (mut master, mut slave) = (0, 0);
        // SAFETY: openpty initializes both descriptors; File owns them once.
        assert_eq!(
            unsafe {
                libc::openpty(
                    &mut master,
                    &mut slave,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            0
        );
        let pair = unsafe {
            (
                std::fs::File::from_raw_fd(master),
                std::fs::File::from_raw_fd(slave),
            )
        };
        for file in [&pair.0, &pair.1] {
            assert_eq!(
                unsafe { libc::fcntl(file.as_raw_fd(), libc::F_SETFD, libc::FD_CLOEXEC) },
                0
            );
        }
        pair
    };
    let size = libc::winsize {
        ws_row: 50,
        ws_col: 240,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: master and the initialized winsize are valid for this ioctl.
    assert_eq!(
        unsafe { libc::ioctl(master.as_raw_fd(), libc::TIOCSWINSZ, &size) },
        0
    );
    (master, slave)
}

/// Both pipes and PTYs are drained on the polling thread, without an unbounded
/// reader join or reliance on EOF. Limit each poll so a noisy child cannot hide
/// its deadline; limit total capture so a failure cannot exhaust the test host.
#[cfg(unix)]
struct Capture {
    reader: Box<dyn Read>,
    bytes: Vec<u8>,
}

#[cfg(unix)]
impl Capture {
    fn new(reader: impl Read + AsRawFd + 'static) -> Self {
        let fd = reader.as_raw_fd();
        // SAFETY: reader owns a live descriptor; preserve its other flags.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        assert!(flags >= 0);
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) },
            0
        );
        Self {
            reader: Box::new(reader),
            bytes: Vec::new(),
        }
    }

    fn drain(&mut self) {
        let mut chunk = [0; 8192];
        for _ in 0..32 {
            match self.reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    assert!(
                        self.bytes.len() + n <= 8 * 1024 * 1024,
                        "capture exceeded 8 MiB"
                    );
                    self.bytes.extend_from_slice(&chunk[..n]);
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(error) if error.raw_os_error() == Some(libc::EIO) => break,
                Err(error) => panic!("read profile output: {error}"),
            }
        }
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes).replace("\r\n", "\n")
    }
}

#[cfg(unix)]
struct ProfileRun {
    child: std::process::Child,
    stdout: Capture,
    stderr: Capture,
    deadline: Instant,
}

#[cfg(unix)]
impl ProfileRun {
    fn spawn(command: Command, stdout_tty: bool, stderr_tty: bool) -> Self {
        Self::spawn_with_env(command, stdout_tty, stderr_tty, &[])
    }

    fn spawn_with_env(
        mut command: Command,
        stdout_tty: bool,
        stderr_tty: bool,
        env: &[(&str, Option<&std::ffi::OsStr>)],
    ) -> Self {
        let stdout_terminal = stdout_tty.then(terminal_pair);
        let stderr_terminal = stderr_tty.then(terminal_pair);
        command
            .env("TERM", "xterm-256color")
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("MALLOC_ARENA_MAX", "2")
            .env_remove("NO_COLOR")
            .env_remove("CLICOLOR")
            .env_remove("CLICOLOR_FORCE")
            .env_remove("CI")
            .env_remove("FORCE_COLOR")
            .env_remove("TTY_COMPATIBLE")
            .env_remove("COLUMNS")
            .env_remove("LINES")
            .stdin(Stdio::null());
        for (name, value) in env {
            match value {
                Some(value) => command.env(name, value),
                None => command.env_remove(name),
            };
        }
        command.stdout(match &stdout_terminal {
            Some((_, slave)) => Stdio::from(slave.try_clone().expect("dup stdout slave")),
            None => Stdio::piped(),
        });
        command.stderr(match &stderr_terminal {
            Some((_, slave)) => Stdio::from(slave.try_clone().expect("dup stderr slave")),
            None => Stdio::piped(),
        });
        // SAFETY: only async-signal-safe calls between fork and exec; tests
        // launched by a background shell must not inherit ignored interrupts.
        unsafe {
            use std::os::unix::process::CommandExt;
            command.pre_exec(move || {
                libc::signal(libc::SIGINT, libc::SIG_DFL);
                libc::signal(libc::SIGTERM, libc::SIG_DFL);
                // Full-screen raw mode opens /dev/tty when stdin is redirected.
                // Give the independently captured stdout PTY a controlling
                // terminal without combining either captured output stream.
                if stdout_tty
                    && (libc::setsid() == -1
                        || libc::ioctl(libc::STDOUT_FILENO, libc::TIOCSCTTY as _, 0) == -1)
                {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let mut child = command.spawn().expect("start public aiperf profile");
        // Command owns duplicate Stdio descriptors until it is dropped.
        drop(command);
        let stdout = match stdout_terminal {
            Some((master, slave)) => {
                drop(slave);
                Capture::new(master)
            }
            None => Capture::new(child.stdout.take().expect("stdout pipe")),
        };
        let stderr = match stderr_terminal {
            Some((master, slave)) => {
                drop(slave);
                Capture::new(master)
            }
            None => Capture::new(child.stderr.take().expect("stderr pipe")),
        };
        Self {
            child,
            stdout,
            stderr,
            deadline: Instant::now() + Duration::from_secs(120),
        }
    }

    fn poll(&mut self) -> Option<ExitStatus> {
        self.stdout.drain();
        self.stderr.drain();
        assert!(
            Instant::now() < self.deadline,
            "profile timed out\nstdout: {}\nstderr: {}",
            self.stdout.text(),
            self.stderr.text()
        );
        self.child.try_wait().expect("poll public profile")
    }

    fn wait(&mut self) -> ExitStatus {
        let status = loop {
            if let Some(status) = self.poll() {
                break status;
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        // Keep the live negative-observation window: parent exit fences its own
        // writes, but not an inherited descendant's late logs. SimClock cannot
        // drive those writers. Bound the observation without waiting for their
        // EOF or joining a blocked capture thread.
        let until = Instant::now() + Duration::from_millis(200);
        while Instant::now() < until {
            self.stdout.drain();
            self.stderr.drain();
            std::thread::sleep(Duration::from_millis(10));
        }
        status
    }

    fn interrupt(&self) {
        nix::sys::signal::kill(
            nix::unistd::Pid::from_raw(self.child.id() as i32),
            nix::sys::signal::Signal::SIGINT,
        )
        .expect("signal public parent");
    }
}

#[cfg(unix)]
impl Drop for ProfileRun {
    fn drop(&mut self) {
        // Also reap on a timeout/assertion failure, before fixture teardown.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(unix)]
#[test]
fn leaf_help_and_config_diagnostics_agree_on_color() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let non_utf8 = OsStr::from_bytes(b"\xff");
    type ColorEnv<'a> = &'a [(&'a str, Option<&'a OsStr>)];
    let cases: &[(&str, bool, bool, ColorEnv<'_>)] = &[
        (
            "no-color beats force",
            true,
            false,
            &[
                ("NO_COLOR", Some(OsStr::new("1"))),
                ("CLICOLOR_FORCE", Some(OsStr::new("1"))),
            ],
        ),
        (
            "empty no-color permits force",
            true,
            true,
            &[
                ("NO_COLOR", Some(OsStr::new(""))),
                ("CLICOLOR_FORCE", Some(OsStr::new("1"))),
            ],
        ),
        (
            "clicolor zero",
            true,
            false,
            &[("CLICOLOR", Some(OsStr::new("0")))],
        ),
        ("unset term", true, false, &[("TERM", None)]),
        (
            "CI on a pipe",
            false,
            false,
            &[("CI", Some(OsStr::new("1")))],
        ),
        (
            "non-UTF-8 no-color",
            true,
            false,
            &[("NO_COLOR", Some(non_utf8))],
        ),
        ("non-UTF-8 term", true, true, &[("TERM", Some(non_utf8))]),
    ];
    let directory = tempfile::tempdir().expect("color fixture");
    let config = directory.path().join("invalid.yaml");
    std::fs::write(&config, "schemaVersion: [invalid]\n").expect("write invalid config");
    for &(label, tty, expected, env) in cases {
        let mut help = Command::new(exec_binary());
        help.args(["profile", "--help"]);
        let mut help = ProfileRun::spawn_with_env(help, tty, tty, env);
        assert!(help.wait().success(), "{label}: {}", help.stderr.text());
        let has_help_ansi = help.stdout.bytes.windows(2).any(|bytes| bytes == b"\x1b[");
        assert_eq!(has_help_ansi, expected, "{label}: {}", help.stdout.text());

        let mut invalid = Command::new(exec_binary());
        invalid.args(["config", "validate"]).arg(&config);
        let mut invalid = ProfileRun::spawn_with_env(invalid, tty, tty, env);
        assert_eq!(invalid.wait().code(), Some(1), "{label}");
        assert!(
            invalid.stderr.text().contains("config invalid"),
            "{label}: {}",
            invalid.stderr.text()
        );
        let has_error_ansi = invalid
            .stderr
            .bytes
            .windows(2)
            .any(|bytes| bytes == b"\x1b[");
        assert_eq!(
            has_error_ansi,
            expected,
            "{label}: {}",
            invalid.stderr.text()
        );
    }
}

#[cfg(unix)]
fn profile_command_with_ui(h: &AIPerfHarness, ui: Option<&str>) -> Command {
    let mut command = Command::new(exec_binary());
    command
        .args([
            "profile",
            "--model",
            DEFAULT_MODEL,
            "--url",
            &h.mock.url,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--random-seed",
            "42",
            "--osl",
            "32",
            "--artifact-dir",
        ])
        .arg(h.artifact_dir.path())
        .args(["--tokenizer", &default_tokenizer()]);
    if let Some(ui) = ui {
        command.args(["--ui", ui]);
    }
    command
}

#[cfg(unix)]
fn profile_command(h: &AIPerfHarness, ui: &str) -> Command {
    profile_command_with_ui(h, Some(ui))
}

// Presentation/stream ownership needs real PTYs and native child processes,
// but not real inference pacing. Keep the live cancellation and HTTP-error
// controls separate so virtual time cannot bypass either external boundary.
#[cfg(unix)]
fn simulated_profile_command(h: &AIPerfHarness, ui: Option<&str>) -> Command {
    let mut command = profile_command_with_ui(h, ui);
    command.args([
        "--dry-run",
        "--dry-run-clock",
        "sim",
        "--dry-run-ttft-ms",
        "20",
        "--dry-run-itl-ms",
        "5",
    ]);
    command
}

#[cfg(unix)]
fn visible(text: &str) -> String {
    regex::Regex::new(r"\x1b\[[0-9;]*m")
        .unwrap()
        .replace_all(text, "")
        .into_owned()
}

#[cfg(unix)]
fn ordered(text: &str, needles: &[&str]) {
    let mut offset = 0;
    for needle in needles {
        offset += text[offset..]
            .find(needle)
            .unwrap_or_else(|| panic!("missing/out-of-order {needle:?}: {text:?}"))
            + needle.len();
    }
}

#[cfg(unix)]
fn assert_startup_order(text: &str) {
    // The suite permits an offline local snapshot; the resolver deliberately
    // emits no validation records for local/built-in sources. Remote-id runs
    // still require both records, rather than conditionally accepting their loss.
    let tokenizer = default_tokenizer();
    if tokenizer.contains('/') && !std::path::Path::new(&tokenizer).is_dir() {
        ordered(
            text,
            &[
                "Starting AIPerf System",
                "[OK] Tokenizer",
                "tokenizer validated",
                "Using --osl without",
            ],
        );
        assert_eq!(text.matches("[OK] Tokenizer").count(), 1, "{text}");
    } else {
        ordered(text, &["Starting AIPerf System", "Using --osl without"]);
        assert!(
            !text.contains("[OK] Tokenizer"),
            "unexpected local-source validation: {text}"
        );
    }
}

#[cfg(unix)]
fn assert_no_wire(text: &str) {
    assert!(
        !text.contains('\u{1e}'),
        "record separator leaked: {text:?}"
    );
    assert!(
        !text.contains("AIPERF_LOG_V1"),
        "transport frame leaked: {text:?}"
    );
    assert!(
        !text.contains("\"event\":\""),
        "protocol frame leaked: {text:?}"
    );
}

#[cfg(unix)]
fn assert_no_late_logs(stdout: &str) {
    let first_table = stdout.find("LLM Metrics").expect("summary table");
    let log_line = regex::Regex::new(r"(?m)^\d{2}:\d{2}:\d{2}\.\d{3} (?:INFO|NOTICE|WARNING|ERROR|DEBUG|TRACE|SUCCESS|CRITICAL)\s").unwrap();
    assert!(
        !log_line.is_match(&stdout[first_table..]),
        "log inside/after summary: {stdout:?}"
    );
    ordered(
        stdout,
        &[
            "LLM Metrics",
            "CLI Command:",
            "Benchmark Duration:",
            "Log File:",
        ],
    );
    let trailer = stdout.rfind("Log File:").unwrap();
    assert!(
        !stdout[trailer..].contains("Processed "),
        "late result log: {stdout:?}"
    );
    assert!(
        !stdout.contains("Native AIPerf run completed"),
        "native completion leaked"
    );
    assert!(
        !stdout.contains("record retention path selected"),
        "internal INFO leaked"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn profile_tty_displays_live_snapshot_and_correlated_cancellation() {
    profile_tty_cancellation(false).await;
}

#[cfg(unix)]
#[tokio::test]
async fn profile_tty_second_interrupt_keeps_summary_without_native_notices() {
    profile_tty_cancellation(true).await;
}

#[cfg(unix)]
async fn profile_tty_cancellation(double_interrupt: bool) {
    let h = AIPerfHarness::new().await;
    let gate_directory = tempfile::tempdir().expect("cancellation gate");
    let drain_gate = gate_directory.path().join("cancel-drain");
    let mut command = Command::new(exec_binary());
    if double_interrupt {
        command.env("AIPERF_TEST_CANCEL_DRAIN_GATE", &drain_gate);
    }
    command
        .args([
            "profile",
            "--model",
            DEFAULT_MODEL,
            "--url",
            &h.mock.url,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--benchmark-duration",
            "20",
            // The oracle-default 30s cadence exceeds this phase; pin a live tick.
            "--stats-interval",
            "1",
            "--concurrency",
            "5",
            // The cancellation gate belongs to the non-shard phase runner.
            // Default-worker escalation has its own artifact boundary test.
            "--workers-max",
            "1",
            "--random-seed",
            "42",
            "--osl",
            "100",
            // The `snapshot ...` rows this test polls belong to the simple
            // view on the independent stderr TTY. Request that view explicitly
            // instead of relying on the stdout-sensitive default UI.
            "--ui",
            "simple",
            "--artifact-dir",
        ])
        .arg(h.artifact_dir.path())
        .args(["--tokenizer", "builtin"]);
    let mut run = ProfileRun::spawn(command, true, true);
    loop {
        let status = run.poll();
        let text = visible(&run.stderr.text());
        let has_completed_request =
            ["snapshot run: ", "snapshot profiling: "]
                .into_iter()
                .any(|prefix| {
                    text.match_indices(prefix).any(|(index, marker)| {
                        text[index + marker.len()..]
                            .split_whitespace()
                            .next()
                            .and_then(|count| count.parse::<u64>().ok())
                            .is_some_and(|count| count > 0)
                    })
                });
        if has_completed_request {
            break;
        }
        assert!(
            status.is_none(),
            "no live snapshot (exit {status:?})\nstderr: {text}\nstdout: {}",
            visible(&run.stdout.text())
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    run.interrupt();
    if double_interrupt {
        // The child acknowledges cancellation while drain is held pending,
        // not after phase completion or after an assumed scheduling delay.
        loop {
            let status = run.poll();
            assert!(
                status.is_none(),
                "exited before cancellation drain: {:?}",
                run.stderr.text()
            );
            if drain_gate.is_file() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(
            !drain_gate.with_extension("forced").exists(),
            "the first interrupt must not already have forced drain"
        );
        run.interrupt();
    }
    let status = run.wait();
    if double_interrupt {
        assert!(
            drain_gate.with_extension("forced").is_file(),
            "the second interrupt must reach the pending drain"
        );
    }
    let stdout = visible(&run.stdout.text());
    let text = &stdout;
    let stderr = run.stderr.text();
    // Both first and second SIGINT keep the single-run reporting outcome:
    // skip-drain never skips aggregation or exports. A clean partial export
    // exits 0; actual cancellation and escalation are independently proven by
    // the artifact and force marker rather than inferred from the exit code.
    assert_eq!(status.code(), Some(0), "PTY: {text}\nstderr: {stderr}");
    assert!(
        ArtifactReader {
            dir: h.artifact_path().to_path_buf()
        }
        .was_cancelled(),
        "the interrupt must have cancelled the run mid-phase: {text}\nstderr: {stderr}"
    );
    assert!(
        !stdout.contains("snapshot "),
        "progress leaked to stdout: {stdout}"
    );
    assert!(
        !stderr.contains("Cancelling…"),
        "cancellation leaked to stderr: {stderr}"
    );
    assert_no_wire(&stderr);
    for stream in [stdout.as_str(), stderr.as_str()] {
        assert!(
            !stream.contains("Cancelling…"),
            "native cancellation notice: {stream}"
        );
        assert!(
            !stream.contains("Skipping drain"),
            "native force notice: {stream}"
        );
    }
    assert!(!text.contains("cancelling (accepted)"), "{text}");
    assert!(!text.contains("cancelling (already_applied)"), "{text}");
    assert!(
        stderr.contains("coverage 1/1 groups"),
        "coverage missing: {stderr}"
    );
    assert!(!text.contains("AIPerf run failed"), "{text}");
    assert!(stdout.contains("CLI Command:"), "stdout: {stdout}");
    assert!(stdout.contains("cancelled early"), "stdout: {stdout}");
    assert_no_wire(&stdout);
    assert_no_late_logs(&stdout);
    assert!(
        h.artifact_dir
            .path()
            .join("partial_profile_export_aiperf.json")
            .exists()
            || h.artifact_dir
                .path()
                .join("profile_export_aiperf.json")
                .exists(),
        "partial report missing"
    );
}

/// An explicit `--ui none` run on a terminal stdout with a redirected stderr
/// gets no invented periodic phase-line output. Lifecycle logs remain Rich
/// stdout. The unauthored default on a terminal is the dashboard, which
/// `profile_default_ui_uses_dashboard_only_on_terminal_stdout` covers.
#[cfg(unix)]
#[tokio::test]
async fn ui_none_with_terminal_stdout_and_redirected_stderr_prints_no_progress() {
    let h = AIPerfHarness::new().await;
    let mut command = Command::new(exec_binary());
    command
        .args([
            "profile",
            "--model",
            DEFAULT_MODEL,
            "--url",
            &h.mock.url,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--benchmark-duration",
            "4",
            "--stats-interval",
            "1",
            "--concurrency",
            "2",
            "--random-seed",
            "42",
            "--osl",
            "8",
            "--ui",
            "none",
            "--artifact-dir",
        ])
        .arg(h.artifact_dir.path())
        .args(["--tokenizer", &default_tokenizer()]);
    // stdout is the independent PTY and stderr is a pipe.
    let mut run = ProfileRun::spawn(command, true, false);
    let status = run.wait();
    let raw = run.stdout.text();
    let stdout = visible(&raw);
    let stderr = run.stderr.text();
    assert!(status.success(), "stdout: {stdout}\nstderr: {stderr}");
    assert_no_wire(&raw);
    assert_no_wire(&stderr);
    assert_startup_order(&stdout);
    assert_startup_order(&stderr);
    ordered(
        &stdout,
        &[
            "Phase profiling (profiling) started",
            "Phase profiling (profiling) complete",
            "LLM Metrics",
            "CLI Command:",
        ],
    );
    assert!(
        raw.contains("\x1b[34mNOTICE   \x1b[0m"),
        "child log not Rich: {raw:?}"
    );
    assert!(
        !stderr.contains("Phase profiling"),
        "lifecycle log on stderr: {stderr}"
    );
    assert!(
        !stderr.contains("phase profiling started ·"),
        "native periodic progress on redirected stderr: {stderr}"
    );
    assert!(
        !stderr.contains("snapshot "),
        "snapshot on redirected stderr: {stderr}"
    );
    assert_no_late_logs(&stdout);
}

/// With no authored `--ui`, the resolved default follows stdout alone: an
/// interactive run acquires the dashboard's alternate screen, while a piped
/// run resolves to `none` and emits neither dashboard fallback nor progress.
#[cfg(unix)]
#[tokio::test]
async fn profile_default_ui_uses_dashboard_only_on_terminal_stdout() {
    for stdout_tty in [false, true] {
        let h = AIPerfHarness::new().await;
        let mut run = ProfileRun::spawn(simulated_profile_command(&h, None), stdout_tty, false);
        let status = run.wait();
        let stdout = run.stdout.text();
        let stderr = run.stderr.text();
        assert!(
            status.success(),
            "stdout_tty={stdout_tty}\nstdout: {stdout}\nstderr: {stderr}"
        );
        assert_eq!(
            stdout.contains("\x1b[?1049h"),
            stdout_tty,
            "dashboard alternate-screen acquisition: {stdout:?}"
        );
        if stdout_tty {
            assert!(
                stdout.contains("\x1b[?1049l"),
                "dashboard did not release stdout: {stdout:?}"
            );
        } else {
            assert!(
                !stderr.contains("--ui dashboard requires an interactive terminal"),
                "headless default resolved to dashboard instead of none: {stderr}"
            );
            assert!(
                !stderr.contains("snapshot ") && !stderr.contains("phase profiling started ·"),
                "headless default emitted simple progress: {stderr}"
            );
        }
    }
}

/// The full matrix keeps stdout and stderr separate even when both are TTYs.
/// Simple progress draws on stderr while logs stay on stdout; a dashboard
/// falls back to simple when only stderr is a terminal. The caller's unauthored
/// default presentation is selected from stdout alone.
#[cfg(unix)]
#[tokio::test]
async fn profile_ui_stream_matrix_preserves_destinations_and_handoff_order() {
    for ui in ["none", "simple", "dashboard"] {
        for (stdout_tty, stderr_tty) in [(false, false), (true, false), (false, true), (true, true)]
        {
            let h = AIPerfHarness::new().await;
            let mut run = ProfileRun::spawn(
                simulated_profile_command(&h, Some(ui)),
                stdout_tty,
                stderr_tty,
            );
            let status = run.wait();
            let stdout = visible(&run.stdout.text());
            let stderr = visible(&run.stderr.text());
            assert!(
                status.success(),
                "ui={ui} stdout_tty={stdout_tty} stderr_tty={stderr_tty}\nstdout: {stdout}\nstderr: {stderr}"
            );
            assert_no_wire(&stdout);
            assert_no_wire(&stderr);
            // Every startup record is echoed before dashboard-only diversion.
            assert_startup_order(&stderr);
            assert!(
                !stderr.contains("Phase profiling (profiling) started"),
                "post-handoff log on stderr: {stderr}"
            );
            assert!(
                !stderr.contains("Processed 2 valid requests"),
                "post-handoff log on stderr: {stderr}"
            );
            assert!(
                !stderr.contains("CLI Command:"),
                "summary on stderr: {stderr}"
            );
            if ui != "dashboard" || !stdout_tty {
                assert_startup_order(&stdout);
                ordered(
                    &stdout,
                    &[
                        "Using --osl without",
                        "Phase profiling (profiling) started",
                        "Phase profiling (profiling) complete",
                        "Processed 2 valid requests",
                        "LLM Metrics",
                    ],
                );
                assert_eq!(
                    stdout
                        .matches("Phase profiling (profiling) started")
                        .count(),
                    1,
                    "{stdout}"
                );
                if stdout_tty {
                    assert!(
                        run.stdout.text().contains("\x1b[34mNOTICE   \x1b[0m"),
                        "NOTICE not Rich-styled"
                    );
                } else {
                    assert!(!run.stdout.text().contains("\x1b["), "ANSI on piped stdout");
                }
            } else {
                // Dashboard log content may occur repeatedly in its screen
                // frames, but no timestamped console records may follow exit.
                assert!(
                    run.stdout.text().contains("\x1b[?1049h"),
                    "dashboard did not acquire stdout"
                );
                let closed = run.stdout.text();
                let end = closed
                    .rfind("\x1b[?1049l")
                    .expect("dashboard released stdout");
                assert_no_late_logs(&visible(&closed[end..]));
            }
            assert_no_late_logs(&stdout);
        }
    }
}

/// The all-failed journey has an exit panel rather than metrics tables; it
/// must preserve stdout errors even with progress on an independent stderr TTY.
#[cfg(unix)]
#[tokio::test]
async fn profile_error_streams_finish_before_the_exit_panel() {
    use aiperf_mock_server::config::MockServerConfig;
    let timestamp = regex::Regex::new(r"(?m)^\d{2}:\d{2}:\d{2}\.\d{3} ").unwrap();
    for ui in ["none", "simple", "dashboard"] {
        for (stdout_tty, stderr_tty) in [(false, true), (true, false)] {
            let h = AIPerfHarness::new_with(MockServerConfig {
                fast: true,
                no_tokenizer: true,
                error_rate: 100.0,
                error_status_codes: vec![500],
                ..MockServerConfig::default()
            })
            .await;
            let mut run = ProfileRun::spawn(profile_command(&h, ui), stdout_tty, stderr_tty);
            let status = run.wait();
            let stdout = visible(&run.stdout.text());
            let stderr = visible(&run.stderr.text());
            assert_eq!(status.code(), Some(1), "stdout: {stdout}\nstderr: {stderr}");
            assert_no_wire(&stdout);
            assert_no_wire(&stderr);
            assert_startup_order(&stderr);
            ordered(&stdout, &["AIPerf System Exit Errors", "Log File:"]);
            assert!(
                !stderr.contains("AIPerf System Exit Errors"),
                "panel on stderr: {stderr}"
            );
            assert!(
                !stderr.contains("inference request(s) failed"),
                "post-handoff error on stderr: {stderr}"
            );
            assert!(
                !stdout.contains("LLM Metrics"),
                "all-failed metrics table: {stdout}"
            );
            let panel = stdout.find("AIPerf System Exit Errors").unwrap();
            assert!(
                !timestamp.is_match(&stdout[panel..]),
                "late error/log inside panel: {stdout}"
            );
            if ui != "dashboard" || !stdout_tty {
                ordered(
                    &stdout,
                    &[
                        "Starting AIPerf System",
                        "Processed 0 valid requests and 2 errors",
                        // The oracle's all-failed ERROR record, logged through
                        // the console handler before the exit panel.
                        "All 2 inference request(s) failed; no successful responses were collected.",
                        "AIPerf System Exit Errors",
                    ],
                );
            }
        }
    }
}

/// Even a deliberately retained slave cannot make capture wait for EOF.
#[cfg(unix)]
#[test]
fn profile_pty_capture_does_not_depend_on_slave_eof() {
    let (master, _retained_slave) = terminal_pair();
    for fd in [master.as_raw_fd(), _retained_slave.as_raw_fd()] {
        // SAFETY: both descriptors remain owned and live here.
        assert_ne!(
            unsafe { libc::fcntl(fd, libc::F_GETFD) } & libc::FD_CLOEXEC,
            0
        );
    }
    let mut capture = Capture::new(master);
    let started = Instant::now();
    capture.drain();
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "drain waited for slave EOF"
    );
}

/// Exercise a real multiline child event without a production test switch:
/// InputsJsonGenerating includes the authored artifact path verbatim.
#[cfg(unix)]
#[tokio::test]
async fn profile_multiline_child_log_is_one_rendered_record_on_pipe_and_tty() {
    for stdout_tty in [false, true] {
        let mut h = AIPerfHarness::new().await;
        h.artifact_dir = tempfile::Builder::new()
            .prefix("tty-first\ntty-second-")
            .tempdir()
            .unwrap();
        let mut run = ProfileRun::spawn(
            simulated_profile_command(&h, Some("none")),
            stdout_tty,
            false,
        );
        let status = run.wait();
        let raw = run.stdout.text();
        let stdout = visible(&raw);
        let stderr = run.stderr.text();
        assert!(status.success(), "stdout: {stdout}\nstderr: {stderr}");
        assert_no_wire(&raw);
        assert_no_wire(&stderr);
        let start = stdout
            .find("Generating inputs.json file at ")
            .expect("child path event");
        let end = start
            + stdout[start..]
                .find("inputs.json file generated in")
                .expect("next child event");
        let event = &stdout[start..end];
        assert!(
            event.contains("tty-first\ntty-second-"),
            "multiline payload changed: {event:?}"
        );
        assert!(
            event.contains("/inputs.json ("),
            "callsite detached from continuation: {event:?}"
        );
        if stdout_tty {
            let second = raw
                .lines()
                .find(|line| visible(line).starts_with("tty-second-"))
                .expect("continuation");
            assert!(
                second.contains("\x1b[2;3m("),
                "suffix bypassed Rich: {second:?}"
            );
        }
        assert!(
            !stderr.contains("Generating inputs.json"),
            "post-handoff child echoed: {stderr}"
        );
        ordered(
            &stdout,
            &[
                "Generating inputs.json",
                "inputs.json file generated in",
                "LLM Metrics",
                "CLI Command:",
            ],
        );
        assert_no_late_logs(&stdout);
    }
}

/// Retain the focused raw-ANSI check of parent and child Rich rendering.
#[cfg(unix)]
#[tokio::test]
async fn profile_tty_stdout_renders_log_lines_like_the_oracle_rich_handler() {
    let h = AIPerfHarness::new().await;
    let mut run = ProfileRun::spawn(simulated_profile_command(&h, Some("none")), true, false);
    let status = run.wait();
    let text = run.stdout.text();
    let stderr = run.stderr.text();
    assert!(status.success(), "PTY: {text}\nstderr: {stderr}");
    let line = |needle: &str| {
        text.lines()
            .find(|line| visible(line).contains(needle))
            .unwrap_or_else(|| panic!("no {needle:?} line on the PTY: {text:?}"))
            .to_owned()
    };
    let time = regex::Regex::new(r"^\x1b\[2;36m\d{2}:\d{2}:\d{2}\.\d{3} \x1b\[0m").unwrap();
    let starting = line("Starting AIPerf System");
    assert!(time.is_match(&starting), "{starting:?}");
    assert!(
        starting.contains("\x1b[36mINFO     \x1b[0mStarting AIPerf System \x1b[2;3m(profile.rs:"),
        "{starting:?}"
    );
    let phase = line("Phase profiling (profiling) started");
    assert!(time.is_match(&phase), "{phase:?}");
    assert!(phase.contains("\x1b[34mNOTICE   \x1b[0m"), "{phase:?}");
    assert!(phase.contains("\x1b[2;3m("), "{phase:?}");
    assert_no_wire(&text);
}
