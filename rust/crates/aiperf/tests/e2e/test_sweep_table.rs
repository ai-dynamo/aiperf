// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming sweep table e2e: deterministic pseudo-TTY runs of
//! native static sweeps on SimClock (live inference only for stopped-output
//! backpressure), asserting the rendered
//! table against the runs' own committed summaries, the console/file sink
//! split (2000-char console truncation vs the full block in the sweep log),
//! the non-UTF-8 ASCII2 box rule, gating, and failing-sink continuity.

// The harness drives a real pseudo-terminal for the TTY gate.
#![cfg(unix)]

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use serde_json::Value;

use std::io::{Read, Seek};
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Deterministic live mock: fixed TTFT/ITL with zero jitter (same recipe as
/// the adaptive-cell e2e), so per-cell summaries are stable across retries.
fn deterministic_mock_config() -> MockServerConfig {
    MockServerConfig {
        ttft: 20.0,
        itl: 5.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    }
}

struct PtyOutput {
    text: String,
    exit_code: i32,
}

/// Spawn `aiperf <args>` with stdout AND stderr attached to one real pty
/// (the sweep table gates on a TTY stdout; bootstrap can mirror to stderr), capturing
/// the interleaved terminal stream until the child exits.
fn run_on_pty(args: &[String], extra_env: &[(&str, &str)], timeout: Duration) -> PtyOutput {
    run_on_pty_in_dir(args, None, extra_env, timeout)
}

/// [`run_on_pty`] with an explicit child working directory (for the default
/// artifact-dir case, which resolves `./artifacts` relative to the cwd).
fn run_on_pty_in_dir(
    args: &[String],
    cwd: Option<&Path>,
    extra_env: &[(&str, &str)],
    timeout: Duration,
) -> PtyOutput {
    run_on_pty_impl(args, cwd, extra_env, timeout, true)
}

/// Capture authoritative stdout separately from bounded bootstrap mirrors.
fn run_on_pty_impl(
    args: &[String],
    cwd: Option<&Path>,
    extra_env: &[(&str, &str)],
    timeout: Duration,
    merge_stderr: bool,
) -> PtyOutput {
    let mut stderr_file = tempfile::tempfile().expect("capture separate stderr");
    let mut master = 0;
    let mut slave = 0;
    // SAFETY: openpty initializes both descriptors on success; each fd is
    // taken into a File exactly once below.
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
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave_stdout = unsafe { std::fs::File::from_raw_fd(slave) };
    let slave_stderr = slave_stdout.try_clone().expect("clone pty slave");
    let flags = unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&master), libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(
        unsafe {
            libc::fcntl(
                std::os::fd::AsRawFd::as_raw_fd(&master),
                libc::F_SETFL,
                flags | libc::O_NONBLOCK,
            )
        },
        0
    );

    let mut command = Command::new(exec_binary());
    command
        .args(args)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .env("TERM", "xterm")
        .stdin(Stdio::null())
        .stdout(Stdio::from(slave_stdout))
        .stderr(if merge_stderr {
            Stdio::from(slave_stderr)
        } else {
            drop(slave_stderr);
            Stdio::from(stderr_file.try_clone().expect("clone stderr capture"))
        });
    if let Some(cwd) = cwd {
        command.current_dir(cwd);
    }
    for (key, value) in extra_env {
        command.env(key, value);
    }
    let mut child = command.spawn().expect("start aiperf on pty");
    // Drop the Command so the parent's copies of the pty slave close: the
    // reader must observe EOF once the child (and any grandchildren) exit.
    drop(command);

    let terminal = Arc::new(Mutex::new(Vec::new()));
    let output = Arc::clone(&terminal);
    let reader = std::thread::spawn(move || {
        let mut chunk = [0; 8192];
        loop {
            match master.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => output.lock().unwrap().extend_from_slice(&chunk[..n]),
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(error) if error.raw_os_error() == Some(libc::EIO) => break,
                Err(error) => panic!("read PTY: {error}"),
            }
        }
    });
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "aiperf did not exit on the pty: {}",
                String::from_utf8_lossy(&terminal.lock().unwrap())
            );
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    // The pty slave moved into the child; EOF/EIO follows after exit.
    reader.join().expect("pty reader");
    let mut text = String::from_utf8_lossy(&terminal.lock().unwrap()).into_owned();
    if !merge_stderr && !status.success() {
        stderr_file.rewind().expect("rewind stderr capture");
        let mut errors = String::new();
        stderr_file
            .read_to_string(&mut errors)
            .expect("read stderr capture");
        text.push_str(&errors);
    }
    PtyOutput {
        text,
        exit_code: status.code().unwrap_or(-1),
    }
}

// Only the stopped-output control needs live inference long enough to stop a
// real dashboard frame. Artifact/table assertions below use the same native
// CLI/engine path with SimClock; the PTY watchdog still bounds an OS-process hang.
fn live_sweep_args(mock_url: &str, artifact_dir: &Path) -> Vec<String> {
    // Warmup is opt-in: omitting every warmup flag skips the phase. An
    // explicit `--warmup-request-count 0` is invalid — the Config v2 phase
    // contract requires requests >= 1.
    shell_split(&format!(
        "profile --model {DEFAULT_MODEL} --url {mock_url} --endpoint-type chat \
         --streaming --tokenizer builtin \
         --output-tokens-mean 4 \
         --extra-inputs ignore_eos:true --random-seed 42 \
         --artifact-dir {}",
        artifact_dir.display()
    ))
}

fn base_sweep_args(mock_url: &str, artifact_dir: &Path) -> Vec<String> {
    let mut args = live_sweep_args(mock_url, artifact_dir);
    args.extend(shell_split(
        "--dry-run --dry-run-clock sim --dry-run-ttft-ms 20 --dry-run-itl-ms 5",
    ));
    args
}

/// Append single-value flags (no magic-list duplicates of sweep axes), and
/// the UI mode last so dashboard cases can swap it out (see `with_ui`).
fn with_fixed_load(mut args: Vec<String>, requests: u32, isl: u32) -> Vec<String> {
    args.extend([
        "--request-count".to_owned(),
        requests.to_string(),
        "--synthetic-input-tokens-mean".to_owned(),
        isl.to_string(),
        "--ui".to_owned(),
        "none".to_owned(),
    ]);
    args
}

/// Replace the trailing `--ui none` pair with another mode (clap rejects a
/// duplicated flag outright).
fn with_ui(mut args: Vec<String>, ui: &str) -> Vec<String> {
    let position = args
        .iter()
        .rposition(|arg| arg == "--ui")
        .expect("fixed-load args carry --ui");
    args.truncate(position);
    args.extend(["--ui".to_owned(), ui.to_owned()]);
    args
}

fn read_cell_summary(cell_dir: &Path) -> Value {
    let path = cell_dir.join("profile_export_aiperf.json");
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("read cell summary {}: {error}", path.display()));
    serde_json::from_slice(&bytes).expect("parse cell summary")
}

/// Every per-cell artifact directory under the sweep root (single-trial
/// sweep cells are direct children).
fn cell_dirs(artifact_dir: &Path) -> Vec<PathBuf> {
    let mut dirs = std::fs::read_dir(artifact_dir)
        .expect("list artifact root")
        .filter_map(|entry| {
            let path = entry.expect("read artifact root entry").path();
            (path.is_dir() && path.join("profile_export_aiperf.json").is_file()).then_some(path)
        })
        .collect::<Vec<_>>();
    dirs.sort();
    dirs
}

/// A stopped terminal (TCOOFF) wedges the dashboard's render thread mid-frame
/// while it holds the shared stdout lock. The bounded restore then degrades
/// and the sweep's final summaries must divert to the run log: the run still
/// exits instead of re-blocking on the wedged renderer.
#[tokio::test]
async fn sweep_dashboard_stopped_terminal_output_still_exits() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    // Enough requests per cell that the render thread keeps drawing (and
    // wedges against the stopped queue) well before the sweep completes.
    let args = with_ui(
        with_fixed_load(live_sweep_args(&h.mock.url, &artifact_dir), 64, 8),
        "dashboard",
    )
    .into_iter()
    .chain(["--concurrency".to_owned(), "10,20".to_owned()])
    .collect::<Vec<_>>();

    let mut master = 0;
    let mut slave = 0;
    let mut size = libc::winsize {
        ws_row: 100,
        ws_col: 240,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: openpty initializes both descriptors on success; each fd is
    // taken into a File exactly once below. BSD (macOS) signatures take
    // mutable termios/winsize pointers; *mut coerces to *const on Linux.
    assert_eq!(
        unsafe {
            libc::openpty(
                &raw mut master,
                &raw mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &raw mut size,
            )
        },
        0
    );
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let flags = unsafe { libc::fcntl(std::os::fd::AsRawFd::as_raw_fd(&master), libc::F_GETFL) };
    assert!(flags >= 0);
    assert_eq!(
        unsafe {
            libc::fcntl(
                std::os::fd::AsRawFd::as_raw_fd(&master),
                libc::F_SETFL,
                flags | libc::O_NONBLOCK,
            )
        },
        0
    );

    // stderr goes to a regular file: it can never block, keeping this scenario
    // scoped to the wedged stdout the dashboard owns.
    let mut stderr_file = tempfile::tempfile().expect("capture separate stderr");
    let mut command = Command::new(exec_binary());
    command
        .args(&args)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .env("TERM", "xterm-256color")
        .env("COLORTERM", "truecolor")
        .env("LC_ALL", "C.UTF-8")
        .stdin(Stdio::from(slave.try_clone().expect("clone pty slave")))
        .stdout(Stdio::from(slave.try_clone().expect("clone pty slave")))
        .stderr(Stdio::from(
            stderr_file.try_clone().expect("clone stderr capture"),
        ));
    // SAFETY: only async-signal-safe calls between fork and exec. The child
    // gets its own session with NO controlling terminal, so the bounded
    // restore's /dev/tty fallback fails deterministically (the degraded path)
    // instead of writing to the developer's terminal on interactive hosts.
    unsafe {
        use std::os::unix::process::CommandExt;
        command.pre_exec(|| {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
            libc::signal(libc::SIGTERM, libc::SIG_DFL);
            libc::setsid();
            Ok(())
        });
    }
    let mut child = command.spawn().expect("start aiperf sweep on pty");
    // Drop the Command so its slave duplicates close; the test keeps its own.
    drop(command);

    let output = Arc::new(Mutex::new(Vec::<u8>::new()));
    let reader = {
        let output = Arc::clone(&output);
        std::thread::spawn(move || {
            let mut chunk = [0; 8192];
            loop {
                match master.read(&mut chunk) {
                    Ok(0) => break,
                    Ok(n) => output.lock().unwrap().extend_from_slice(&chunk[..n]),
                    Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) if error.raw_os_error() == Some(libc::EIO) => break,
                    Err(error) => panic!("read PTY: {error}"),
                }
            }
        })
    };

    // Let the dashboard come up and complete one synchronized frame, then stop
    // terminal output: the next frame wedges the render thread mid-write while
    // it holds the shared stdout lock. (Stopping output before startup instead
    // wedges the dashboard's synchronous first draw on the main thread — a
    // different, earlier path than the one under test.)
    let frame_deadline = Instant::now() + scaled_deadline(Duration::from_secs(60));
    loop {
        let seen = {
            let bytes = output.lock().unwrap();
            bytes
                .windows(b"\x1b[?2026l".len())
                .any(|window| window == b"\x1b[?2026l")
        };
        if seen {
            break;
        }
        assert!(
            Instant::now() < frame_deadline,
            "dashboard never completed a frame:\n{}",
            String::from_utf8_lossy(&output.lock().unwrap())
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(
        unsafe { libc::tcflow(std::os::fd::AsRawFd::as_raw_fd(&slave), libc::TCOOFF) },
        0,
        "TCOOFF"
    );

    // The run must exit while output stays stopped: before the gate the
    // final summaries re-blocked on the wedged renderer's stdout lock and the
    // process never exited.
    let deadline = Instant::now() + scaled_deadline(Duration::from_secs(90));
    let mut exited = None;
    while exited.is_none() && Instant::now() < deadline {
        exited = child.try_wait().expect("poll sweep child");
        if exited.is_none() {
            std::thread::sleep(Duration::from_millis(20));
        }
    }
    // Resume output so a wedged pre-gate child unwinds for its capture.
    assert_eq!(
        unsafe { libc::tcflow(std::os::fd::AsRawFd::as_raw_fd(&slave), libc::TCOON) },
        0,
        "TCOON"
    );
    let Some(status) = exited else {
        let _ = child.kill();
        let _ = child.wait();
        stderr_file.rewind().expect("rewind stderr capture");
        let mut errors = String::new();
        stderr_file
            .read_to_string(&mut errors)
            .expect("read stderr capture");
        panic!(
            "sweep did not exit with terminal output stopped:\nstdout: {}\nstderr: {errors}",
            String::from_utf8_lossy(&output.lock().unwrap())
        );
    };
    drop(slave);
    reader.join().expect("pty reader");
    let text = String::from_utf8_lossy(&output.lock().unwrap()).into_owned();
    assert!(status.success(), "sweep failed on the stopped pty:\n{text}");

    // The degraded path diverts the final summary to the run log instead of
    // the wedged terminal: it must be in the sweep log and never on the pty.
    let sweep_log = artifact_dir.join("logs").join("aiperf.log");
    let log_text = std::fs::read_to_string(&sweep_log)
        .unwrap_or_else(|error| panic!("read {}: {error}", sweep_log.display()));
    assert!(
        log_text.contains("Sweep results: 2 of 2 runs succeeded"),
        "sweep log is missing the diverted summary:\n{log_text}"
    );
    assert!(
        !text.contains("Sweep results:"),
        "the summary reached the stopped terminal instead of the run log:\n{text}"
    );

    // Both cells really ran: their artifact summaries exist.
    assert_eq!(
        cell_dirs(&artifact_dir).len(),
        2,
        "expected both sweep cells under {}",
        artifact_dir.display()
    );
}

/// A piped run that never enters a dashboard must not take the degraded
/// diversion. With stdout not a terminal and no `--ui` authored, the
/// resolved UI is `none` (the compiler's headless `derived_ui`), no dashboard session
/// ever sets `DEGRADED_RESTORE`, and the post-release helper is not reached.
/// The sweep still completes and publishes both cells with no alternate-screen
/// or degraded-restore bytes on the pipe. The static-sweep summary itself is
/// dashboard-gated, so a pipe has no summary to divert; the adaptive-search
/// stop note is the one non-TTY-reachable `emit_post_release` site and is
/// covered by `test_adaptive_search_cells`.
#[tokio::test]
async fn sweep_non_tty_default_ui_completes_without_degraded_diversion() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    // Deliberately no `--ui`: `derived_ui` resolves `none` because stdout is
    // a pipe, which is the exact non-TTY branch under test.
    let args = format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --dry-run --dry-run-clock sim --dry-run-ttft-ms 20 --dry-run-itl-ms 5 \
         --tokenizer builtin --request-count 8 --concurrency 10,20 \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --extra-inputs ignore_eos:true --random-seed 42",
        h.mock.url
    );
    let r = h.run(&args);
    assert!(
        r.success(),
        "piped sweep failed:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    assert_eq!(
        cell_dirs(&artifact_dir).len(),
        2,
        "both sweep cells must publish under {}",
        artifact_dir.display()
    );
    for (name, stream) in [("stdout", &r.stdout), ("stderr", &r.stderr)] {
        assert!(
            !stream.contains("[dashboard restore incomplete"),
            "{name} must not report a degraded restore on a non-dashboard run:\n{stream}"
        );
        assert!(
            !stream.contains("\x1b[?1049h"),
            "{name} must not enter the alternate screen on a non-dashboard run:\n{stream}"
        );
    }
}

/// Locate the summary of the cell whose variation values match exactly.
fn find_cell_summary(artifact_dir: &Path, values: &[(&str, u64)]) -> Value {
    for dir in cell_dirs(artifact_dir) {
        let summary = read_cell_summary(&dir);
        let variation_values = &summary["run_info"]["variation"]["values"];
        if values
            .iter()
            .all(|(key, expected)| variation_values[*key].as_u64() == Some(*expected))
        {
            return summary;
        }
    }
    panic!("no cell with variation values {values:?} under {artifact_dir:?}");
}

/// The exact formatted cells one sweep-table row must carry for one cell:
/// the parameter values in sorted-key order, the four headline metrics from
/// the run's own committed summary (two decimals, the oracle
/// `_format_metric_value` rule), and the trials count.
fn expected_row_cells(summary: &Value, params: &[&str]) -> Vec<String> {
    let headline = |metric: &str, stat: &str| {
        let value = summary[metric][stat]
            .as_f64()
            .unwrap_or_else(|| panic!("missing {metric}.{stat} in cell summary"));
        format!("{value:.2}")
    };
    let mut cells: Vec<String> = params.iter().map(|param| param.to_string()).collect();
    cells.extend([
        headline("output_token_throughput", "avg"),
        headline("time_to_first_token", "p99"),
        headline("inter_token_latency", "p99"),
        headline("request_latency", "p95"),
        "1".to_owned(),
    ]);
    cells
}

/// Assert one console/file block line carries every expected cell in order.
fn assert_row_present(block: &str, cells: &[String], context: &str) {
    let found = block.lines().any(|line| {
        let mut cursor = 0usize;
        cells.iter().all(|cell| {
            if let Some(position) = line[cursor..].find(cell) {
                cursor += position + cell.len();
                true
            } else {
                false
            }
        })
    });
    assert!(found, "missing row {cells:?} in {context}:\n{block}");
}

#[tokio::test]
async fn sweep_table_tty_two_cells_render_and_sink_split() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    let args = with_fixed_load(base_sweep_args(&h.mock.url, &artifact_dir), 4, 8)
        .into_iter()
        .chain(["--concurrency".to_owned(), "10,20".to_owned()])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "sweep failed on the pty:\n{}", run.text);

    // The console shows the SIMPLE_HEAVY header and both accumulated rows.
    for header in [
        "concurrency",
        "output_token_throughput",
        "time_to_first_token",
        "inter_token_latency",
        "request_latency",
        "trials",
    ] {
        assert!(
            run.text.contains(header),
            "console is missing the {header} column:\n{}",
            run.text
        );
    }
    assert!(
        run.text.contains('\u{2501}'),
        "console is missing the heavy header rule:\n{}",
        run.text
    );

    let row10 = expected_row_cells(
        &find_cell_summary(&artifact_dir, &[("phases.profiling.concurrency", 10)]),
        &["10"],
    );
    let row20 = expected_row_cells(
        &find_cell_summary(&artifact_dir, &[("phases.profiling.concurrency", 20)]),
        &["20"],
    );
    assert_row_present(&run.text, &row10, "console");
    assert_row_present(&run.text, &row20, "console");

    // The sweep log file carries the full accumulated block: its last block
    // (after the last header) holds both rows.
    let sweep_log = artifact_dir.join("logs").join("aiperf.log");
    let file_text = std::fs::read_to_string(&sweep_log)
        .unwrap_or_else(|error| panic!("read {}: {error}", sweep_log.display()));
    let last_header = file_text
        .rfind("output_token_throughput")
        .expect("sweep log is missing the table header");
    let last_block = &file_text[last_header..];
    assert_row_present(last_block, &row10, "sweep log file");
    assert_row_present(last_block, &row20, "sweep log file");
    assert!(
        last_block.contains('\u{2501}'),
        "sweep log is missing the heavy header rule:\n{last_block}"
    );

    // Per-run logs must not receive the table (console/file sink split).
    let cell_dir = cell_dirs(&artifact_dir)
        .into_iter()
        .find(|dir| dir.ends_with("concurrency_10"))
        .expect("concurrency_10 cell dir");
    let run_log_text = std::fs::read_to_string(cell_dir.join("logs").join("aiperf.log"))
        .expect("read per-run log");
    assert!(
        !run_log_text.contains("output_token_throughput   time_to_first_token"),
        "per-run log must not carry the sweep table:\n{run_log_text}"
    );
}

#[tokio::test]
async fn sweep_table_default_artifact_dir_logs_at_pre_auto_name_root() {
    // With NO --artifact-dir, the sweep log lands at
    // ./artifacts/logs/aiperf.log — the oracle's `setup_rich_logging` binds
    // the log file to the unresolved first config's artifact dir, and the
    // auto-named subdir only arrives later via `ArtifactDirResolver`.
    // Run in a scratch cwd so `./artifacts` is isolated.
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let work = tempfile::TempDir::new().expect("scratch workdir");
    let args = shell_split(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat \
         --streaming --tokenizer builtin --output-tokens-mean 4 \
         --dry-run --dry-run-clock sim --dry-run-ttft-ms 20 --dry-run-itl-ms 5 \
         --extra-inputs ignore_eos:true --random-seed 42 \
         --request-count 4 --synthetic-input-tokens-mean 8 --ui none \
         --concurrency 10,20",
        h.mock.url
    ));
    let run = run_on_pty_in_dir(
        &args,
        Some(work.path()),
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "sweep failed on the pty:\n{}", run.text);

    let default_root = work.path().join("artifacts");
    let sweep_log = default_root.join("logs").join("aiperf.log");
    let file_text = std::fs::read_to_string(&sweep_log).unwrap_or_else(|error| {
        panic!(
            "sweep log must land at the pre-auto-name root {}: {error}",
            sweep_log.display()
        )
    });
    assert!(
        file_text.contains("output_token_throughput"),
        "sweep log at the pre-auto-name root is missing the table:\n{file_text}"
    );

    // The auto-named subdir (every direct child directory of the default
    // root) must NOT carry the sweep log.
    for entry in std::fs::read_dir(&default_root).expect("list default artifact root") {
        let path = entry.expect("read default root entry").path();
        if path.is_dir()
            && path.file_name().and_then(|name| name.to_str()) != Some("logs")
            && path.join("logs").join("aiperf.log").exists()
        {
            panic!(
                "sweep log must not land under the auto-named subdir {}",
                path.display()
            );
        }
    }
}

#[tokio::test]
async fn sweep_table_ascii2_on_non_utf8_sink() {
    // CPython only reports a narrow encoding for the C locale when UTF-8
    // mode is explicitly off (PEP 538 coerces it to UTF-8 otherwise), so
    // ASCII2 requires PYTHONUTF8=0 alongside LC_ALL=C.
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    let args = with_fixed_load(base_sweep_args(&h.mock.url, &artifact_dir), 4, 8)
        .into_iter()
        .chain(["--concurrency".to_owned(), "10,20".to_owned()])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[
            ("COLUMNS", "900"),
            ("LC_ALL", "C"),
            ("LANG", "C"),
            ("PYTHONUTF8", "0"),
        ],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "sweep failed on the pty:\n{}", run.text);
    assert!(
        run.text.contains("| phases.profiling.concurrency |"),
        "ASCII2 sink must draw the | border:\n{}",
        run.text
    );
    // Other renderers (console_txt artifacts) draw heavy glyphs on any sink;
    // the sweep table's own block must be pure ASCII2.
    let table_start = run
        .text
        .find("+-")
        .expect("ASCII2 sink must draw the +- border");
    let table_end = run.text[table_start..]
        .find("(table.rs:")
        .expect("ASCII2 table must carry the source suffix");
    let table_block = &run.text[table_start..table_start + table_end];
    assert!(
        !table_block.contains('\u{2501}'),
        "ASCII2 sweep table must not draw the heavy rule:\n{table_block}"
    );
}

#[tokio::test]
async fn sweep_table_simple_heavy_under_c_locale_coercion() {
    // The oracle reads `sys.stdout.encoding`: with LC_ALL set (not bare),
    // CPython enables PEP 540 UTF-8 mode, so LC_ALL=C alone still draws
    // SIMPLE_HEAVY.
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    let args = with_fixed_load(base_sweep_args(&h.mock.url, &artifact_dir), 4, 8)
        .into_iter()
        .chain(["--concurrency".to_owned(), "10,20".to_owned()])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C"), ("LANG", "C")],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "sweep failed on the pty:\n{}", run.text);
    assert!(
        run.text.contains('\u{2501}'),
        "C-locale coercion must draw the heavy rule:\n{}",
        run.text
    );
    assert!(
        run.text.contains("phases.profiling.concurrency"),
        "coerced UTF-8 sink must render the table header:\n{}",
        run.text
    );
}

#[tokio::test]
async fn sweep_table_truncates_console_but_file_stays_full() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    // Sixteen cells over two long-named axes: the final accumulated block is
    // several times the 2000-char console limit.
    let args = base_sweep_args(&h.mock.url, &artifact_dir)
        .into_iter()
        .chain(
            [
                "--concurrency".to_owned(),
                "5,10,15,20".to_owned(),
                "--synthetic-input-tokens-mean".to_owned(),
                "8".to_owned(),
                "--request-count".to_owned(),
                "2,4,8,16".to_owned(),
            ]
            .into_iter(),
        )
        .collect::<Vec<_>>();
    // Count console emissions on stdout, not the interleaved bootstrap mirror.
    let run = run_on_pty_impl(
        &args,
        None,
        &[("COLUMNS", "120"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(300),
        false,
    );
    assert_eq!(run.exit_code, 0, "sweep failed on the pty:\n{}", run.text);

    let sweep_log = artifact_dir.join("logs").join("aiperf.log");
    let file_text = std::fs::read_to_string(&sweep_log)
        .unwrap_or_else(|error| panic!("read {}: {error}", sweep_log.display()));
    let last_header = file_text
        .rfind("output_token_throughput")
        .expect("sweep log is missing the table header");
    let last_block = &file_text[last_header..];
    assert!(
        last_block.chars().count() > 2000,
        "test premise: the final block must exceed the console limit, got {} chars",
        last_block.chars().count()
    );
    // The file's final block lists every one of the sixteen cells.
    for concurrency in ["5", "10", "15", "20"] {
        for requests in ["2", "4", "8", "16"] {
            assert_row_present(
                last_block,
                &[concurrency.to_owned(), requests.to_owned()],
                "sweep log file",
            );
        }
    }

    // The console carries one truncated, suffixed emission per cell.
    // Count on the de-wrapped stream: the naive char-wrap can split the
    // suffix token itself across a slice boundary, and the pty's ONLCR
    // output processing rewrites every \n to \r\n, so normalize first.
    let continuation_indent = format!(
        "\n{}",
        " ".repeat(aiperf::sweep::table::CONSOLE_PREFIX_CELLS)
    );
    // These are semantic text assertions, not ANSI-byte parity: SGR style
    // boundaries can split a source locator before its colon.
    let sgr = regex::Regex::new(r"\x1b\[[0-9;]*m").unwrap();
    let plain = sgr.replace_all(&run.text, "");
    let console = plain
        .replace("\r\n", "\n")
        .replace(&continuation_indent, "");
    // sweep_table.rs renders a second display-cell/word-wrap pass after the
    // handler's character wrap. Its continuation indent need not equal the
    // handler's prefix budget, so unwrap whitespace inside source tokens too.
    let source_tokens: String = console.chars().filter(|ch| !ch.is_whitespace()).collect();
    assert_eq!(
        source_tokens.matches("(table.rs:").count(),
        16,
        "every cell's console emission must carry the source suffix: {console}"
    );
    // Early rows survive on the console (short blocks fit the wrap)...
    let first_row = expected_row_cells(
        &find_cell_summary(
            &artifact_dir,
            &[
                ("phases.profiling.concurrency", 5),
                ("phases.profiling.requests", 2),
            ],
        ),
        &["5", "2"],
    );
    assert_row_present(&console, &first_row, "console");
    // ...but the tail row of the over-long final block is truncated away
    // everywhere on the console while the file keeps it.
    let tail_row = expected_row_cells(
        &find_cell_summary(
            &artifact_dir,
            &[
                ("phases.profiling.concurrency", 20),
                ("phases.profiling.requests", 16),
            ],
        ),
        &["20", "16"],
    );
    assert_row_present(last_block, &tail_row, "sweep log file tail");
    assert!(
        !console
            .lines()
            .any(|line| tail_row.iter().all(|cell| line.contains(cell.as_str()))),
        "the tail row must be truncated from the console"
    );
}

#[tokio::test]
async fn sweep_table_failing_sink_continues_the_sweep() {
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    // Poison the sweep log: a regular file in the way of `logs/` makes the
    // pinned append open fail. The observer must warn and the sweep must
    // continue.
    let logs_path = artifact_dir.join("logs");
    std::fs::write(&logs_path, b"not a directory").expect("plant a file in the sweep log's way");

    let args = with_fixed_load(base_sweep_args(&h.mock.url, &artifact_dir), 4, 8)
        .into_iter()
        .chain(["--concurrency".to_owned(), "10,20".to_owned()])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(
        run.exit_code, 0,
        "a failing sweep-table sink must not fail the sweep:\n{}",
        run.text
    );
    let row10 = expected_row_cells(
        &find_cell_summary(&artifact_dir, &[("phases.profiling.concurrency", 10)]),
        &["10"],
    );
    assert_row_present(&run.text, &row10, "console");
    assert!(
        run.text.contains("could not open the sweep table log file"),
        "the sink failure must surface as a warning:\n{}",
        run.text
    );
}

#[tokio::test]
async fn sweep_table_gating_suppresses_pipe_flag_single_variation_and_dashboard() {
    // Each sub-run gets its own artifact root: the pinned sweep aggregate is
    // write-once per root, and the gating cases exercise several sweeps.
    let h = AIPerfHarness::new_with(deterministic_mock_config()).await;
    // Non-TTY stdout: no table anywhere, and no sweep log file is created.
    let artifact_dir = h.artifact_dir.path().to_path_buf();
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --dry-run --dry-run-clock sim --dry-run-ttft-ms 20 --dry-run-itl-ms 5 \
         --tokenizer builtin --request-count 4 --concurrency 10,20 \
         --synthetic-input-tokens-mean 8 --output-tokens-mean 4 \
         --extra-inputs ignore_eos:true --ui none --random-seed 42",
        h.mock.url
    ));
    assert!(r.success(), "piped sweep failed: {}", r.stderr);
    assert!(
        !r.stderr.contains("output_token_throughput"),
        "piped run must not show the table:\n{}",
        r.stderr
    );
    assert!(
        !artifact_dir.join("logs").join("aiperf.log").exists(),
        "piped run must not create the sweep log"
    );
    let fresh_root = || {
        tempfile::TempDir::new()
            .expect("create per-case artifact root")
            .keep()
    };

    // --no-sweep-table on a TTY: still no table.
    let args = with_fixed_load(base_sweep_args(&h.mock.url, &fresh_root()), 4, 8)
        .into_iter()
        .chain([
            "--concurrency".to_owned(),
            "30,40".to_owned(),
            "--no-sweep-table".to_owned(),
        ])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "flagged sweep failed:\n{}", run.text);
    assert!(
        !run.text.contains("output_token_throughput"),
        "--no-sweep-table must suppress the table:\n{}",
        run.text
    );

    // A single variation never emits the table, TTY or not.
    let args = with_fixed_load(base_sweep_args(&h.mock.url, &fresh_root()), 4, 8)
        .into_iter()
        .chain(["--concurrency".to_owned(), "10".to_owned()])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(
        run.exit_code, 0,
        "single-variation run failed:\n{}",
        run.text
    );
    assert!(
        !run.text.contains("concurrency   output_token_throughput"),
        "a single variation must not emit the table:\n{}",
        run.text
    );

    // --log-level warning filters the INFO table record from BOTH sinks
    // (the oracle's level filter drops it before the handlers).
    let artifact_dir = fresh_root();
    let args = with_fixed_load(base_sweep_args(&h.mock.url, &artifact_dir), 4, 8)
        .into_iter()
        .chain([
            "--concurrency".to_owned(),
            "10,20".to_owned(),
            "--log-level".to_owned(),
            "warning".to_owned(),
        ])
        .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "warn-level sweep failed:\n{}", run.text);
    assert!(
        !run.text.contains("output_token_throughput"),
        "a warn-level console must not show the table:\n{}",
        run.text
    );
    let sweep_log = artifact_dir.join("logs").join("aiperf.log");
    let log_text = std::fs::read_to_string(&sweep_log).unwrap_or_default();
    assert!(
        !log_text.contains("output_token_throughput"),
        "a warn-level sweep log must not receive the table:\n{log_text}"
    );

    // Dashboard + sweep is accepted natively (the oracle rejects it). This
    // harness has no controlling terminal, so the dashboard cannot enter raw
    // mode and the sweep falls back to standard progress; the one-screen
    // behavior is proven by `test_dashboard_ui::
    // dashboard_drives_a_concurrency_sweep_on_one_screen`.
    let args = with_ui(
        with_fixed_load(base_sweep_args(&h.mock.url, &fresh_root()), 4, 8),
        "dashboard",
    )
    .into_iter()
    .chain(["--concurrency".to_owned(), "10,20".to_owned()])
    .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(run.exit_code, 0, "dashboard sweep failed:\n{}", run.text);
    // This PTY is not the child's controlling terminal, so the dashboard
    // cannot open it: the sweep warns once and runs both configurations
    // with standard progress.
    assert_eq!(
        run.text.matches("could not start the dashboard").count(),
        1,
        "one fallback warning for the whole sweep:\n{}",
        run.text
    );
    assert_eq!(run.text.matches("CLI Command:").count(), 2, "{}", run.text);

    // Dashboard + multi-trial (still multi-run) runs the same way.
    let args = with_ui(
        with_fixed_load(base_sweep_args(&h.mock.url, &fresh_root()), 4, 8),
        "dashboard",
    )
    .into_iter()
    .chain([
        "--concurrency".to_owned(),
        "10".to_owned(),
        "--num-profile-runs".to_owned(),
        "2".to_owned(),
    ])
    .collect::<Vec<_>>();
    let run = run_on_pty(
        &args,
        &[("COLUMNS", "900"), ("LC_ALL", "C.UTF-8")],
        Duration::from_secs(120),
    );
    assert_eq!(
        run.exit_code, 0,
        "dashboard multi-trial failed:\n{}",
        run.text
    );
    assert_eq!(
        run.text.matches("could not start the dashboard").count(),
        1,
        "one fallback warning for the whole multi-run:\n{}",
        run.text
    );
    assert_eq!(run.text.matches("CLI Command:").count(), 2, "{}", run.text);

    // Dashboard + adaptive search needs a planner helper this harness does
    // not install; `test_dashboard_ui::
    // dashboard_drives_an_adaptive_search_as_an_open_plan` covers it with the
    // fixture planner.
}
