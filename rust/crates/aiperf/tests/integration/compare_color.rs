// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf compare` takes its colour decision from the shared
//! `aiperf_core::terminal::color` policy through `run`'s `stdout_color_enabled()`
//! call. The in-crate tests drive `run_into` with an explicit `color`, so only
//! the binary catches a transposed argument in that call, or a table that
//! decides styling from its own `stdout.is_terminal()` probe instead of from
//! the policy's answer.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use aiperf_test_support::native_executable;

/// The declared workload both sides share. `compare` withholds a `worse` or
/// `better` verdict unless the two summaries positively establish equal work, so
/// a fixture meant to reach the colored `worse` arm must carry this evidence.
const SHARED_WORKLOAD: &str = r#""input_config": {"datasets": [{"name": "main", "type": "synthetic", "prompts": {"isl": {"mean": 550.0}}}]}"#;

/// Write one summary export whose `request_latency` carries `avg`, with the
/// shared workload declaration when `declare_workload` is set. `status` is an
/// optional raw JSON envelope fragment used by the real-binary status controls.
fn write_summary_with_status(
    directory: &Path,
    name: &str,
    avg: f64,
    declare_workload: bool,
    status: &str,
) -> PathBuf {
    let path = directory.join(name);
    let workload = if declare_workload {
        format!(", {SHARED_WORKLOAD}")
    } else {
        String::new()
    };
    let body =
        format!(r#"{{"request_latency": {{"unit": "ms", "avg": {avg}}}{workload}{status}}}"#);
    std::fs::write(&path, body).expect("write summary");
    path
}

fn write_summary_with(directory: &Path, name: &str, avg: f64, declare_workload: bool) -> PathBuf {
    write_summary_with_status(directory, name, avg, declare_workload, "")
}

fn write_summary(directory: &Path, name: &str, avg: f64) -> PathBuf {
    write_summary_with(directory, name, avg, true)
}

/// Two summaries with the same declared workload whose one shared metric got
/// worse, so the verdict cell is the `worse` arm of the colored path.
fn worse_pair() -> (tempfile::TempDir, PathBuf, PathBuf) {
    let directory = tempfile::tempdir().expect("compare color fixture directory");
    let a = write_summary(directory.path(), "a.json", 50.0);
    let b = write_summary(directory.path(), "b.json", 60.0);
    (directory, a, b)
}

fn compare_with_color_env(a: &Path, b: &Path, extra_env: &[(&str, &str)]) -> Output {
    let mut command = Command::new(native_executable::binary(env!("CARGO_BIN_EXE_aiperf")));
    command
        .arg("compare")
        .arg(a)
        .arg(b)
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("CLICOLOR")
        .env_remove("TERM")
        .env_remove("CI");
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command.output().expect("run aiperf compare")
}

fn has_sgr(bytes: &[u8]) -> bool {
    bytes.windows(2).any(|window| window == b"\x1b[")
}

/// `CLICOLOR_FORCE` colours a piped table — the policy's force arm wins off a
/// tty — and `NO_COLOR` outranks it. Had `print_report` left `comfy_table` to
/// probe stdout itself, the forced case would print plain bytes, so this is
/// the end-to-end proof that the shared policy owns the decision.
#[test]
fn clicolor_force_colors_a_piped_compare_table_and_no_color_outranks_it() {
    let (_directory, a, b) = worse_pair();

    let plain = compare_with_color_env(&a, &b, &[]);
    assert_eq!(plain.status.code(), Some(0), "{plain:?}");
    let plain_stdout = String::from_utf8_lossy(&plain.stdout);
    assert!(plain_stdout.contains("worse"), "{plain_stdout}");
    assert!(
        !has_sgr(&plain.stdout),
        "a piped compare with no override must stay plain:\n{plain_stdout}"
    );

    let forced = compare_with_color_env(&a, &b, &[("CLICOLOR_FORCE", "1")]);
    assert_eq!(forced.status.code(), Some(0), "{forced:?}");
    let forced_stdout = String::from_utf8_lossy(&forced.stdout);
    assert!(forced_stdout.contains("worse"), "{forced_stdout}");
    assert!(
        has_sgr(&forced.stdout),
        "CLICOLOR_FORCE must colour the verdict cell on a pipe:\n{forced_stdout}"
    );

    let suppressed = compare_with_color_env(&a, &b, &[("CLICOLOR_FORCE", "1"), ("NO_COLOR", "1")]);
    assert_eq!(suppressed.status.code(), Some(0), "{suppressed:?}");
    let suppressed_stdout = String::from_utf8_lossy(&suppressed.stdout);
    assert!(suppressed_stdout.contains("worse"), "{suppressed_stdout}");
    assert!(
        !has_sgr(&suppressed.stdout),
        "NO_COLOR must outrank CLICOLOR_FORCE for the same consumer:\n{suppressed_stdout}"
    );
}

/// Control for the fixture above: the same forced-color latency regression
/// with no declared workload is `workload unknown`, never `worse`. Without this
/// the colored test could pass or fail on missing evidence rather than color.
#[test]
fn forced_color_undeclared_workload_withholds_worse() {
    let directory = tempfile::tempdir().expect("compare color fixture directory");
    let a = write_summary_with(directory.path(), "a.json", 50.0, false);
    let b = write_summary_with(directory.path(), "b.json", 60.0, false);

    let output = compare_with_color_env(&a, &b, &[("CLICOLOR_FORCE", "1")]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("workload unknown"), "{stdout}");
    assert!(!stdout.contains("worse"), "{stdout}");
    assert!(has_sgr(&output.stdout), "{stdout}");
}

/// Real-process controls for both supported status locations. Withheld pairs
/// retain their numeric deltas and successful report exit, and status text
/// cannot inject terminal controls.
#[test]
fn native_and_selected_run_status_withhold_verdicts_in_the_real_binary() {
    for (a_status, b_status, expected, expected_disclosure) in [
        (
            r#", "was_cancelled": true"#,
            "",
            "run incomplete",
            "Run status A: cancelled",
        ),
        (
            "",
            r#", "metadata": false"#,
            "run incomplete",
            "Run status B: status unverifiable: malformed metadata.",
        ),
        (
            r#", "metadata": {"aiperf_native": null}"#,
            "",
            "run incomplete",
            "Run status A: status unverifiable: malformed metadata.aiperf_native.",
        ),
        (
            r#", "metadata": {"aiperf_native": {"profile_artifact_contract": "agentx-1.0.12",
            "is_complete": false,
                "incomplete_reason": "worker group evicted",
                "runtime_submission_invalid_reasons": []}}"#,
            "",
            "run incomplete",
            "Run status A: incomplete",
        ),
        (
            "",
            r#", "metadata": {"aiperf_native": {"profile_artifact_contract": "agentx-1.0.12",
            "is_complete": true,
                "runtime_submission_invalid_reasons": ["bad\u001b[31m"]}}"#,
            "run invalid",
            r"bad\u{1b}[31m",
        ),
    ] {
        let directory = tempfile::tempdir().expect("compare status fixture directory");
        let a = write_summary_with_status(directory.path(), "a.json", 50.0, true, a_status);
        let b = write_summary_with_status(directory.path(), "b.json", 60.0, true, b_status);
        let output = compare_with_color_env(&a, &b, &[]);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains(expected), "{stdout}");
        assert!(stdout.contains(expected_disclosure), "{stdout}");
        assert!(stdout.contains("+20.00%"), "{stdout}");
        assert!(!stdout.contains("worse"), "{stdout}");
        assert!(!stdout.contains("better"), "{stdout}");
        assert!(!has_sgr(&output.stdout), "{stdout:?}");
    }
}

/// A zero delta remains `same`, not `run incomplete`, even though malformed
/// metadata is disclosed. This distinguishes a value observation from the
/// directional quality judgment that the run-status gate replaces.
#[test]
fn malformed_metadata_preserves_a_zero_delta_same_verdict() {
    let directory = tempfile::tempdir().expect("compare status fixture directory");
    let a = write_summary_with_status(
        directory.path(),
        "a.json",
        50.0,
        true,
        r#", "metadata": null"#,
    );
    let b = write_summary(directory.path(), "b.json", 50.0);
    let output = compare_with_color_env(&a, &b, &[]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("same"), "{stdout}");
    assert!(
        stdout.contains("Run status A: status unverifiable: malformed metadata."),
        "{stdout}"
    );
    assert!(!stdout.contains("run incomplete"), "{stdout}");
    assert!(
        !stdout.contains("Performance verdicts withheld"),
        "{stdout}"
    );
}

/// Selected exports preserve same-named custom metrics at the root while their
/// authoritative status is nested. Those metric objects must not fail closed.
#[test]
fn selected_status_named_custom_metrics_do_not_withhold_verdicts() {
    let directory = tempfile::tempdir().expect("compare selected metric fixture directory");
    let status = r#", "is_complete": {"unit": "requests", "avg": 1.0},
        "incomplete_reason": {"unit": "requests", "avg": 1.0},
        "runtime_submission_invalid_reasons": {"unit": "requests", "avg": 0.0},
        "metadata": {"aiperf_native": {"profile_artifact_contract": "agentx-1.0.12",
            "is_complete": true,
            "runtime_submission_invalid_reasons": []}}"#;
    let a = write_summary_with_status(directory.path(), "a.json", 50.0, true, status);
    let b = write_summary_with_status(directory.path(), "b.json", 60.0, true, status);
    let output = compare_with_color_env(&a, &b, &[]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("worse"), "{stdout}");
    assert!(!stdout.contains("run incomplete"), "{stdout}");
    assert!(!stdout.contains("run invalid"), "{stdout}");
}
