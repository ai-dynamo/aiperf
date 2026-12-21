// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The experimental-release notice.
//!
//! Every `aiperf profile` run logs one warning saying the Rust version is
//! experimental, in every UI mode and at every log level, to the console and
//! to that run's `logs/aiperf.log`. These tests inspect the raw child stdout and the log
//! files. Delete this file together with `src/experimental.rs`.

use std::path::{Path, PathBuf};

use crate::common;
use common::*;

/// A fragment of the notice that the console's line wrapping cannot split.
const NOTICE: &str = "AIPerf (Rust) is experimental";

async fn harness() -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..Default::default()
    })
    .await
}

fn run_case(h: &AIPerfHarness, extra: &str) -> RunResult {
    run_case_env(h, extra, &[])
}

fn run_case_env(h: &AIPerfHarness, extra: &str, env: &[(&str, &str)]) -> RunResult {
    let mut env = env.to_vec();
    env.push(("COLUMNS", "400"));
    let result = h.run_env_without(
        &format!(
            "--model test-model --url {} --endpoint-type chat --streaming \
             --request-count 2 --workers-max 1 --tokenizer builtin {extra}",
            h.mock.url
        ),
        &env,
        &["LINES", "FORCE_COLOR", "TTY_COMPATIBLE"],
    );
    assert!(
        result.success(),
        "profile failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    result
}

/// Every `logs/aiperf.log` under `root`, excluding archived generations.
fn run_logs(root: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.file_name().is_some_and(|n| n == ".aiperf-history") {
                continue;
            }
            if path.is_dir() {
                pending.push(path);
            } else if path.ends_with("logs/aiperf.log") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn count_in_log(path: &Path) -> usize {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
        .matches(NOTICE)
        .count()
}

#[tokio::test]
async fn headless_run_logs_the_notice_once_to_stdout_and_the_run_log() {
    let h = harness().await;
    let result = run_case(&h, "--concurrency 1 --ui none");
    assert_eq!(
        result.stdout.matches(NOTICE).count(),
        1,
        "stdout:\n{}",
        result.stdout
    );
    let log = result.artifacts.dir.join("logs/aiperf.log");
    assert_eq!(count_in_log(&log), 1, "{}", log.display());
}

/// No level hides it: `--log-level error` and `AIPERF_LOG=off` (also in its
/// field-qualified form, which outranks any plain target directive) suppress
/// every other warning, in the console and in the run log, but not the notice.
#[tokio::test]
async fn suppressing_log_levels_do_not_hide_the_notice() {
    for (extra, env) in [
        ("--log-level error", None),
        ("", Some("off")),
        ("", Some("aiperf::mandatory_notice[message]=off")),
    ] {
        // A fresh harness per case: each run log must hold only its own run.
        let h = harness().await;
        let label = format!("{extra} AIPERF_LOG={env:?}");
        let env: Vec<(&str, &str)> = env.map(|e| ("AIPERF_LOG", e)).into_iter().collect();
        let result = run_case_env(&h, &format!("--concurrency 1 --ui none {extra}"), &env);
        assert_eq!(
            result.stdout.matches(NOTICE).count(),
            1,
            "{label}; stdout:\n{}",
            result.stdout
        );
        let log = result.artifacts.dir.join("logs/aiperf.log");
        let text = std::fs::read_to_string(&log).expect("read run log");
        let warnings: Vec<&str> = text
            .lines()
            .filter(|line| line.contains(" - WARNING - "))
            .collect();
        assert_eq!(warnings.len(), 1, "{label}: {text}");
        assert!(warnings[0].contains(NOTICE), "{label}: {text}");
        assert!(!text.contains(" - INFO - "), "{label}: {text}");
        // The notice is not one of the oracle's pre-handoff stderr records.
        assert!(
            !result.stderr.contains(NOTICE),
            "{label}; stderr:\n{}",
            result.stderr
        );
    }
}

#[tokio::test]
async fn simple_run_logs_the_notice_once_to_stdout_and_the_run_log() {
    let h = harness().await;
    let result = run_case(&h, "--concurrency 1 --ui simple");
    assert_eq!(
        result.stdout.matches(NOTICE).count(),
        1,
        "stdout:\n{}",
        result.stdout
    );
    let log = result.artifacts.dir.join("logs/aiperf.log");
    assert_eq!(count_in_log(&log), 1, "{}", log.display());
}

#[tokio::test]
async fn each_sweep_run_logs_the_notice_into_its_own_run_log() {
    let h = harness().await;
    let result = run_case(&h, "--concurrency 1,2 --ui none");
    assert_eq!(
        result.stdout.matches(NOTICE).count(),
        2,
        "one notice per run; stdout:\n{}",
        result.stdout
    );
    let with_notice: Vec<(PathBuf, usize)> = run_logs(h.artifact_path())
        .into_iter()
        .map(|path| {
            let count = count_in_log(&path);
            (path, count)
        })
        .filter(|(_, count)| *count > 0)
        .collect();
    assert_eq!(
        with_notice.len(),
        2,
        "two run logs carry the notice: {with_notice:?}"
    );
    assert!(
        with_notice.iter().all(|(_, count)| *count == 1),
        "each run log carries it once: {with_notice:?}"
    );
}

/// Under `--ui dashboard` the header tags the phase name and the notice
/// reaches the dashboard's log pane, not only the scrollback behind it. The
/// compact pane scrolls the early line out of view, so maximize it (`6`).
#[cfg(unix)]
#[tokio::test]
async fn dashboard_shows_the_header_tag_and_the_notice_in_its_log_pane() {
    use crate::pty::{PtyRun, tail};

    let h = AIPerfHarness::new_with(MockServerConfig {
        ttft: 20.0,
        itl: 5.0,
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let mut run = PtyRun::spawn(&format!(
        "profile --model test-model --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 400 --concurrency 4 --tokenizer builtin \
         --workers-max 1 --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_screen("· EXPERIMENTAL");
    run.press(b"6");
    run.wait_for_screen(NOTICE);
    run.press(b"\x03");
    // Cancelling this early can leave nothing to export, so only the
    // terminal restore is asserted, not the exit code.
    let (_code, text) = run.finish();
    assert!(
        text.contains("\x1b[?1049l"),
        "the dashboard restores the terminal: {}",
        tail(&text)
    );
}
