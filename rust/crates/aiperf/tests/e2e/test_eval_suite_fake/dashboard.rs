// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval run --ui dashboard` on a pseudo-terminal over the fake
//! container runtime: the evaluation page shows the suite live (steps, live
//! trials with their stage and model activity, the repetition map, finished
//! trials), ctrl+c cancels through the suite's signal owner, and the
//! terminal is restored before the summary or recovery guidance prints. The
//! dashboard is the default on a terminal; without one, `--ui dashboard`
//! warns and falls back to simple progress.

use crate::pty::{PtyRun, tail};

use super::*;

/// A mock whose every model call takes about `ttft_ms`, so trials stay
/// visibly live on the dashboard.
async fn slow_mock(ttft_ms: f64) -> AIPerfHarness {
    AIPerfHarness::new_with(MockServerConfig {
        workers: 2,
        no_tokenizer: true,
        ttft: ttft_ms,
        itl: 1.0,
        chat_bash_script: true,
        chat_bash_script_commands: vec![COMMAND.to_owned()],
        ..MockServerConfig::default()
    })
    .await
}

/// Save a live `ctrl+s` screenshot and wait for its confirmation toast.
fn screenshot(run: &mut PtyRun, saved: &mut usize) {
    run.press(b"\x13");
    *saved += 1;
    run.wait_for_line("the screenshot confirmation", |line| {
        line.contains("Screenshot Saved")
    });
}

/// Copy the run's live screenshots to `AIPERF_E2E_SCREENSHOT_OUT`, when set,
/// for visual review.
fn keep_screenshots(screenshots: &std::path::Path) {
    let Ok(out) = std::env::var("AIPERF_E2E_SCREENSHOT_OUT") else {
        return;
    };
    fs::create_dir_all(&out).unwrap();
    for entry in fs::read_dir(screenshots).unwrap() {
        let path = entry.unwrap().path();
        fs::copy(
            &path,
            std::path::Path::new(&out).join(path.file_name().unwrap()),
        )
        .unwrap();
    }
}

/// Occurrences of `needle` in `text`.
fn count(text: &str, needle: &str) -> usize {
    text.matches(needle).count()
}

#[tokio::test]
async fn eval_run_dashboard_shows_the_suite_live_and_restores_the_terminal() {
    let fixture = Fixture::new();
    let harness = slow_mock(1500.0).await;
    let config = fixture.config(&harness.mock.url, 2);
    let script = fixture.script(
        "faults.json",
        &json!({ "faults": [{ "task": "gamma", "op": "verifier", "times": 1 }] }),
    );
    let run_dir = fixture.root.path().join("run");
    let mut run = PtyRun::spawn_with_env(
        &format!(
            "eval run {} -o {} --ui dashboard",
            config.display(),
            run_dir.display()
        ),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    run.wait_for(b"\x1b[?1049h", "the alternate screen");
    // The plan, the live trial table with a stage, and the repetition map.
    run.wait_for_dashboard("Repetition Map (6)");
    run.wait_for_dashboard("Active Trials (");
    run.wait_for_line("a live attempt in its agent stage", |line| {
        line.contains("agent") && (line.contains("alpha") || line.contains("beta"))
    });
    run.wait_for_dashboard("Steps:");
    // Model activity accumulates live from the observed calls.
    run.wait_for_line("live model activity", |line| {
        line.contains("Model:") && !line.contains(" 0 calls")
    });
    run.wait_for_dashboard("Finished Trials (");
    let mut saved = 0;
    screenshot(&mut run, &mut saved);
    // A finished trial lands in the history with its outcome.
    run.wait_for_line("a finished trial", |line| {
        line.contains("Finished Trials (") && !line.contains("Finished Trials (0)")
    });
    screenshot(&mut run, &mut saved);
    // Maximize the repetition map, then the active trials, and restore.
    run.press(b"3");
    run.wait_for_dashboard("not run");
    screenshot(&mut run, &mut saved);
    run.press(b"2");
    run.wait_for_dashboard("Active Trials (");
    screenshot(&mut run, &mut saved);
    run.press(b"1");
    let (code, text) = run.finish();
    let screenshots = run_dir.with_file_name("run.screenshots");
    let svgs = fs::read_dir(&screenshots)
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .is_ok_and(|e| e.path().extension().is_some_and(|x| x == "svg"))
        })
        .count();
    assert_eq!(svgs, saved, "every ctrl+s saved a new SVG beside the run");
    assert!(
        !run_dir.join("screenshots").exists(),
        "never inside the run"
    );
    keep_screenshots(&screenshots);
    assert_eq!(code, Some(0), "exit; output tail: {}", tail(&text));
    assert_eq!(
        count(&text, "\x1b[?1049h"),
        1,
        "the alternate screen is entered once"
    );
    let leave = text
        .rfind("\x1b[?1049l")
        .expect("left the alternate screen");
    let summary = text
        .find("aiperf.eval.run-summary/1")
        .expect("the suite summary JSON");
    assert!(leave < summary, "terminal restored before the summary");
    assert!(text[leave..].contains("\x1b[?25h"), "cursor shown again");
    assert!(
        text.contains("\x1b[?2026h"),
        "frames use synchronized output"
    );
    assert_final_artifacts(&run_dir);
}

#[tokio::test]
async fn eval_run_dashboard_ctrl_c_cancels_through_the_suite_and_says_how_to_resume() {
    let fixture = Fixture::new();
    let harness = slow_mock(4000.0).await;
    let config = fixture.config(&harness.mock.url, 2);
    let script = fixture.script("none.json", &json!({}));
    let run_dir = fixture.root.path().join("run");
    // No `--ui`: on a terminal the dashboard is the default.
    let mut run = PtyRun::spawn_with_env(
        &format!("eval run {} -o {}", config.display(), run_dir.display()),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    run.wait_for_line("a live attempt in its agent stage", |line| {
        line.contains("agent") && line.contains("alpha")
    });
    // ctrl+c arrives as a key in raw mode; the dashboard raises SIGINT for
    // the suite's signal owner.
    run.press(b"\x03");
    // The raw bytes keep the toast even when the cancel finishes within a
    // frame of it (the emulated final screen is the console again).
    run.wait_for(b"Cancelling Evaluation", "the cancelling toast");
    let (code, text) = run.finish();
    assert_ne!(code, Some(0), "a cancelled suite fails; {}", tail(&text));
    let leave = text
        .rfind("\x1b[?1049l")
        .expect("left the alternate screen");
    let cancelled = text
        .find("cancelled by operator shutdown signal")
        .expect("the cancellation error");
    assert!(leave < cancelled, "terminal restored before the error");
    assert!(
        text.contains(&format!("aiperf eval resume -- '{}'", run_dir.display())),
        "resume guidance; {}",
        tail(&text)
    );
    let events = journal(&run_dir);
    assert!(!events.iter().any(|event| event["kind"] == "closed"));
}

#[tokio::test]
async fn eval_run_dashboard_without_a_terminal_falls_back_to_progress_lines() {
    let fixture = Fixture::new();
    let harness = mock().await;
    let config = fixture.config(&harness.mock.url, 2);
    let script = fixture.script("none.json", &json!({}));
    let run_dir = fixture.root.path().join("run");
    let result = harness.run_no_server_env(
        &format!(
            "eval run '{}' -o '{}' --ui dashboard",
            config.display(),
            run_dir.display()
        ),
        &[(FAKE_ENV, script.to_str().unwrap())],
    );
    assert!(
        result.success(),
        "exit={} stderr={}",
        result.exit_code,
        result.stderr
    );
    assert!(
        result
            .stderr
            .contains("--ui dashboard requires an interactive terminal"),
        "{}",
        result.stderr
    );
    assert!(!result.stdout.contains("\x1b[?1049h"));
    assert!(!result.stderr.contains("\x1b[?1049h"));
    assert_final_artifacts(&run_dir);
}
