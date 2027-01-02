// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![allow(clippy::field_reassign_with_default)]

use crate::common;
#[cfg(unix)]
use crate::pty::{PtyRun, tail};
use common::*;

use aiperf_mock_server::config::MockServerConfig;

/// Render the actual dashboard at an explicitly controlled virtual instant.
fn virtual_dashboard_screen(
    dashboard: &mut aiperf::tui::app::Dashboard,
    clock: &aiperf_core::clock::SimClock,
) -> String {
    let area = ratatui::layout::Rect::new(0, 0, 160, 50);
    let mut buffer = ratatui::buffer::Buffer::empty(area);
    dashboard.render(
        area,
        &mut buffer,
        clock.now_ns(),
        clock.now_ns() as f64 / 1e9,
    );
    (0..area.height)
        .map(|y| {
            (0..area.width)
                .map(|x| buffer[(x, y)].symbol())
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Virtual companion to both PTY Ctrl-C and externally delivered SIGINT. The
/// transient toast expires at exactly five seconds; cancellation itself must
/// remain visible until the authoritative terminal, however late that arrives.
#[test]
fn simclock_dashboard_cancel_outlives_toast_until_the_terminal() {
    use aiperf::tui::app::{Dashboard, Effect};
    use aiperf::tui::keymap::Action;
    use aiperf::tui::model::{PhaseKind, PhaseStats};

    for external_signal in [false, true] {
        let clock = aiperf_core::clock::SimClock::new_at(1_000_000_000);
        let mut dashboard = Dashboard::new("virtual cancellation");
        dashboard.on_phase_progress(
            PhaseKind::Profiling,
            PhaseStats {
                start_ns: Some(clock.now_ns()),
                requests_sent: 4,
                requests_completed: 1,
                total_expected_requests: Some(100),
                ..Default::default()
            },
            clock.now_ns(),
        );
        let cancel_at = clock.now_ns();
        let mono = cancel_at as f64 / 1e9;
        if external_signal {
            dashboard.on_cancel_requested(mono);
            dashboard.on_cancel_requested(mono); // repeated signal observation is idempotent
        } else {
            assert_eq!(dashboard.run(Action::Quit, mono), [Effect::Cancel]);
        }
        let first = virtual_dashboard_screen(&mut dashboard, &clock);
        assert_eq!(first.matches("Cancelling Benchmark").count(), 1, "{first}");
        for offset in [4_999_999_999, 5_000_000_000, 5_000_000_001, 30_000_000_000] {
            clock.advance_to(cancel_at + offset);
            let screen = virtual_dashboard_screen(&mut dashboard, &clock);
            assert_eq!(
                screen.contains("Cancelling Benchmark"),
                offset < 5_000_000_000,
                "{screen}"
            );
            assert!(
                screen.contains("Cancelling"),
                "cancellation cleared before terminal: {screen}"
            );
        }
        assert_eq!(
            dashboard.run(Action::Quit, clock.now_ns() as f64 / 1e9),
            [Effect::ForceQuit]
        );
        dashboard.on_run_finished();
        let screen = virtual_dashboard_screen(&mut dashboard, &clock);
        assert!(
            !screen.contains("Cancelling"),
            "terminal did not settle cancellation: {screen}"
        );
    }
}

/// Block until the mock has completed `more` chat requests beyond what it had
/// completed when called, then give the client a moment to settle the reply
/// it just received. Callers ask for two, not one, because a readiness probe
/// that reaches the chat route also counts as a completed request.
///
/// A Ctrl-C that lands before the first profiled record exits through the
/// No-results guard (exit 1, "No profile results to export") rather than the graceful single-run
/// partial-results cancel (exit 0) these tests pin. Gating the signal on a
/// completed request removes that race instead of accepting either exit.
#[cfg(unix)]
fn wait_for_completed_requests(h: &AIPerfHarness, more: u64) {
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    let at_least = completed.get() + more;
    let deadline = std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(60));
    while completed.get() < at_least {
        assert!(
            std::time::Instant::now() < deadline,
            "the mock completed {} of {at_least} requests before the deadline",
            completed.get()
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    std::thread::sleep(std::time::Duration::from_millis(200));
}

#[tokio::test]
async fn dashboard_mode_without_a_terminal_falls_back_to_standard_progress() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --tokenizer builtin --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
         --output-tokens-stddev 0",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), 2);
    assert_eq!(
        r.stderr
            .matches("--ui dashboard requires an interactive terminal; stdout is not a TTY")
            .count(),
        1,
        "expected one fallback notice in raw stderr: {}",
        r.stderr
    );
    assert!(
        r.stderr.starts_with("--ui dashboard requires an interactive terminal; stdout is not a TTY, falling back to --ui simple\n"),
        "fallback must be the bare first stderr line before SystemStarting: {}", r.stderr
    );
    assert!(
        !r.stdout
            .contains("--ui dashboard requires an interactive terminal; stdout is not a TTY")
    );
    assert!(!r.stdout.contains("\u{1b}[?1049h"));
    assert!(
        !r.stderr.contains("\u{1b}[?1049h"),
        "no alternate-screen frame may reach stderr either: {}",
        r.stderr
    );
    // Oracle `_apply_verbosity_and_ui` resolves the fallback itself, so the
    // recorded run carries the mode that presented, not the one requested.
    assert_eq!(
        r.artifacts.json()["input_config"]["runtime"]["ui"],
        "simple",
        "resolved runtime.ui"
    );
}

/// A Config-v2 `runtime.ui: dashboard` is not a CLI-authored UI: the oracle's
/// converter derives `none` over it when stdout is not a terminal
/// (`_apply_verbosity_and_ui`), and its dashboard guard never sees the YAML
/// value. So there is no fallback warning and no progress; only an explicit
/// `--ui dashboard` warns (see the test above).
#[tokio::test]
async fn dashboard_from_config_without_a_terminal_resolves_none() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let config_dir = tempfile::tempdir().expect("config tempdir");
    let config_path = config_dir.path().join("dashboard.yaml");
    let config = format!(
        "schemaVersion: '2.0'\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 2\n    prompts:\n      isl: 32\n      osl: 8\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      requests: 2\n  runtime:\n    ui: dashboard\n",
        h.mock.url
    );
    std::fs::write(&config_path, config).expect("write dashboard config");
    let r = h.run(&format!(
        "--config {} --workers-max 1 --tokenizer builtin --export-level raw",
        config_path.display()
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), 2);
    for (stream, text) in [("stdout", &r.stdout), ("stderr", &r.stderr)] {
        assert!(
            !text.contains("--ui dashboard requires an interactive terminal"),
            "Config-v2 dashboard must not warn on {stream}: {text}"
        );
        assert!(
            !text.contains("\u{1b}[?1049h"),
            "no alternate-screen frame on {stream}: {text}"
        );
    }
    assert!(
        !r.stderr.contains("snapshot ") && !r.stderr.contains("phase profiling started ·"),
        "a `none` run emits no simple progress: {}",
        r.stderr
    );
    assert_eq!(
        r.artifacts.json()["input_config"]["runtime"]["ui"],
        "none",
        "resolved runtime.ui"
    );
}

/// With stderr piped (this harness, CI, log
/// capture), the native `--ui simple` suppresses the live status rows — the
/// `stderr().is_terminal()` gate in `profile/progress.rs` — while the oracle
/// emits tqdm ANSI bar updates into the pipe. The native suppression of the
/// row renderer is the kept behavior; this pin locks it: a piped simple-mode
/// run carries no ANSI escape anywhere on stderr, and the results still land
/// on stdout. Plain periodic progress remains present for a longer run,
/// pinned by
/// `simple_mode_on_a_pipe_prints_progress_and_keeps_lifecycle_logs`.
#[tokio::test]
async fn simple_mode_on_a_pipe_emits_no_ansi_progress() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui simple --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --tokenizer builtin --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
         --output-tokens-stddev 0",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), 2);
    assert!(
        !r.stderr.contains('\u{1b}'),
        "a piped --ui simple run must not emit ANSI progress; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stdout.contains("NVIDIA AIPerf | LLM Metrics"),
        "the results table still renders on stdout; stdout:\n{}",
        r.stdout
    );
}

/// `--ui none` suppresses the live rows by mode rather than by terminal
/// detection (unit-pinned in `profile/progress.rs`:
/// `RunProgress::new(UiType::None)` is never rendering). The e2e half of the
/// contract: a piped none-mode run succeeds with clean stderr and the
/// results on stdout, identical in shape to simple-on-a-pipe.
#[tokio::test]
async fn none_mode_on_a_pipe_emits_no_ansi_progress() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui none --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --tokenizer builtin --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
         --output-tokens-stddev 0",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert_eq!(r.artifacts.raw_records().len(), 2);
    assert!(
        !r.stderr.contains('\u{1b}'),
        "a piped --ui none run must not emit ANSI progress; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stdout.contains("NVIDIA AIPerf | LLM Metrics"),
        "the results table still renders on stdout; stdout:\n{}",
        r.stdout
    );
}

/// A headless run narrates its native lifecycle on stdout at the real
/// boundaries, in order: tokenizer loaded, resident dataset backing store
/// ready, system configured, then the profiling, processing, stopping and
/// shutdown transitions (`entrypoints.rs`, `online_execution.rs`), all before
/// the results table. The lines carry native content only — no Python
/// mmap/class/registry text — and each appears exactly once in a single run.
#[tokio::test]
async fn none_mode_on_a_pipe_logs_the_run_lifecycle_in_order() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui none --request-count 2 --concurrency 1 --workers-max 1 \
         --export-level raw --tokenizer builtin --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
         --output-tokens-stddev 0",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    let lifecycle = [
        "Tokenizer(s) configured in",
        // The ns-precision companion to the quantised `Native dataset loaded
        // in {:.2} seconds` line; a receipt reads `dataset_load_ns` from it.
        "Native dataset load duration dataset_load_ns=",
        "Native resident dataset backing store ready",
        "Native response tokenizer ready",
        "AIPerf System is CONFIGURED",
        "Native profiling execution started",
        "System state: ready -> profiling",
        "System state: profiling -> processing",
        "System state: processing -> stopping",
        "System state: stopping -> shutdown",
    ];
    let mut offset = 0;
    for needle in lifecycle {
        assert_eq!(
            r.stdout.matches(needle).count(),
            1,
            "{needle:?} must appear exactly once; stdout:\n{}",
            r.stdout
        );
        let found = r.stdout[offset..].find(needle).unwrap_or_else(|| {
            panic!(
                "{needle:?} is missing or out of order after byte {offset}; stdout:\n{}",
                r.stdout
            )
        });
        offset += found + needle.len();
    }
    // Section titles (Per User, Active, Usage) share the main title prefix.
    // Pin the exact main heading, not a substring count across all sections.
    let headings: Vec<_> = r
        .stdout
        .split_inclusive('\n')
        .scan(0usize, |position, line| {
            let start = *position;
            *position += line.len();
            Some((start, line))
        })
        .filter(|(_, line)| line.trim() == "NVIDIA AIPerf | LLM Metrics")
        .collect();
    assert_eq!(headings.len(), 1, "{}", r.stdout);
    assert!(
        headings[0].0 >= offset,
        "summary preceded shutdown: {}",
        r.stdout
    );
}

/// Piped simple progress uses plain stderr lines, while lifecycle logs stay
/// on stdout ahead of the results. Exact throttle cadence is pinned by the
/// deterministic progress-view tests rather than scheduler timing.
#[tokio::test]
async fn simple_mode_on_a_pipe_prints_progress_and_keeps_lifecycle_logs() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui simple --benchmark-duration 6 --concurrency 2 --workers-max 1 \
         --export-level raw --tokenizer builtin --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
         --output-tokens-stddev 0",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert!(
        r.stderr.contains("phase profiling started · "),
        "a piped --ui simple run emits throttled progress lines; stderr:\n{}",
        r.stderr
    );
    assert!(
        !r.stderr.contains('\u{1b}') && !r.stderr.contains('\r'),
        "a piped stderr carries no ANSI or carriage returns; stderr:\n{}",
        r.stderr
    );
    let phase_started = "Phase profiling (profiling) started";
    let phase_complete = "Phase profiling (profiling) complete";
    assert_eq!(
        r.stdout.matches(phase_started).count(),
        1,
        "the lifecycle narrative stays on stdout; stdout:\n{}",
        r.stdout
    );
    let started = r.stdout.find(phase_started).expect("phase start");
    let complete = r.stdout.find(phase_complete).expect("phase complete");
    let results = r
        .stdout
        .find("NVIDIA AIPerf | LLM Metrics")
        .expect("the results table still renders on stdout");
    assert!(
        started < complete && complete < results,
        "lifecycle precedes the results; stdout:\n{}",
        r.stdout
    );
}

/// A piped run with no `--ui` authored falls under the oracle's
/// headless defaulting (`_apply_verbosity_and_ui`, pinned 62510dc2b): the
/// presentation resolves to `none`, so no progress lines print — default and
/// `--ui none` runs stay byte-silent where the oracle prints nothing.
#[tokio::test]
async fn default_mode_on_a_pipe_stays_silent_on_progress() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let r = h.run(&format!(
        "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --benchmark-duration 6 --concurrency 2 --workers-max 1 \
         --export-level raw --tokenizer builtin --synthetic-input-tokens-mean 32 \
         --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
         --output-tokens-stddev 0",
        h.mock.url
    ));
    assert!(r.success(), "profile failed: {}", r.stderr);
    assert!(
        !r.stderr.contains("phase profiling started · "),
        "a default piped run must not print progress lines; stderr:\n{}",
        r.stderr
    );
    assert!(
        !r.stderr.contains('\u{1b}'),
        "a default piped run must not emit ANSI progress; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stdout.contains("NVIDIA AIPerf | LLM Metrics"),
        "the results table still renders on stdout; stdout:\n{}",
        r.stdout
    );
}

/// An `aiperf` process attached to a pseudo-terminal, with its raw output.
/// The last few KiB of `text` for a failure message, cut on a char boundary
/// (dashboard output is full of multi-byte box-drawing glyphs). Only the unix
/// PTY harness and its tests call this.
#[cfg(unix)]
/// An adaptive-scale run under `--ui dashboard` streams its measurement
/// windows live: the adaptive page opens on the first window, plots the
/// windows with their verdicts, `s` switches the plotted SLA, and the run
/// exits cleanly with the terminal restored.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_plots_adaptive_measurement_windows_live() {
    let mut cfg = MockServerConfig {
        no_tokenizer: true,
        ttft: 15.0,
        itl: 2.0,
        // Gentle saturation: the ramp takes several windows, so the run
        // outlives the first live-table publication.
        ttft_concurrency_quad_ms: 0.4,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        ..MockServerConfig::default()
    };
    cfg.workers = 1;
    let h = AIPerfHarness::new_with(cfg).await;
    let config = h.artifact_path().join("adaptive_dashboard.yaml");
    std::fs::create_dir_all(h.artifact_path()).expect("artifact dir");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 1000\n    prompts:\n      isl: 32\n      osl: 8\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 8\n      duration: 30.0\n      adaptive_scale:\n        enabled: true\n        control_variable: concurrency\n        min_concurrency: 1\n        assessment_period: 1.0\n        min_completed_requests: 1\n        sustain_duration: 10.0\n        strategy:\n          type: ramp_until_fail\n          step_policy: sla_margin\n          base_step: 3\n          max_step_multiplier: 1\n      sla:\n        request_latency:\n          p95:\n            le: 100\n        goodput:\n          avg:\n            ge: 0.1\n",
            h.mock.url
        ),
    )
    .expect("write adaptive config");
    let mut run = PtyRun::spawn(&format!(
        "profile --config {} --extra-inputs ignore_eos:true --workers-max 1 --ui dashboard \
         --stats-interval 1 --tokenizer builtin --no-gpu-telemetry --artifact-dir {}",
        config.display(),
        h.artifact_path().display()
    ));
    run.wait_for_screen("Measurement Intervals");
    run.wait_for_screen("Control Values");
    run.wait_for_screen("request_latency p95 ≤ 100");
    run.press(b"s");
    run.wait_for_screen("goodput avg ≥ 0.1");
    // The run page's live metrics flow even though adaptive phases never use
    // the exact-fold path. A 1 s live interval keeps the first table well
    // inside the run however fast a loaded host fails the ramp.
    run.press(b"\t");
    run.wait_for_dashboard("Req Latency");
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(0), "output tail: {tail}");
    assert_eq!(
        text.matches("\x1b[?1049h").count(),
        1,
        "output tail: {tail}"
    );
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    assert!(
        after_screen.contains("Adaptive scale (profiling): "),
        "the adaptive outcome stays on the console: {after_screen}"
    );
}

/// A distributed adaptive-scale run (two worker groups, controller-owned
/// dispatch) plots its measurement windows live: the controller's credit
/// issuer runs the one adaptive controller and publishes each window, which
/// reaches the parent's adaptive page through the same event channel.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_plots_distributed_adaptive_windows_from_the_controller() {
    let cfg = MockServerConfig {
        no_tokenizer: true,
        ttft: 15.0,
        itl: 2.0,
        // Gentle saturation: the ramp takes several windows, so the run
        // outlives the first live-table publication.
        ttft_concurrency_quad_ms: 0.4,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    std::fs::create_dir_all(h.artifact_path()).expect("artifact dir");
    let config = h.artifact_path().join("distributed_adaptive.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  models: [{DEFAULT_MODEL}]\n  endpoint:\n    urls: [\"{}\"]\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 2000\n    prompts:\n      isl: 32\n      osl: 8\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 64\n      requests: 1000000\n      duration: 30.0\n      adaptive_scale:\n        enabled: true\n        control_variable: concurrency\n        min_concurrency: 1\n        maximum: 48\n        assessment_period: 1.0\n        min_completed_requests: 1\n        sustain_duration: 10.0\n        strategy:\n          type: ramp_until_fail\n          step_policy: sla_margin\n          base_step: 3\n          max_step_multiplier: 1\n      sla:\n        request_latency:\n          p95:\n            le: 100\n\nruntime:\n  workers: 4\n  worker_groups: 2\n  dispatch: centralized\n  ui: dashboard\n",
            h.mock.url
        ),
    )
    .expect("write distributed adaptive config");
    let mut run = PtyRun::spawn(&format!(
        "profile --config {} --random-seed 42 --extra-inputs ignore_eos:true \
         --tokenizer builtin --no-gpu-telemetry --artifact-dir {}",
        config.display(),
        h.artifact_path().display()
    ));
    // Controller-owned routing needs more than one worker per group.
    run.wait_for_screen("Measurement Intervals");
    run.wait_for_screen("request_latency p95 ≤ 100");
    run.wait_for_screen("discover");
    // The run page's live metrics flow from the worker groups through the
    // controller under controller-owned dispatch, and its progress rates
    // derive from the controller's authored phase bounds.
    run.press(b"\t");
    run.wait_for_dashboard("Req Latency");
    run.wait_for_line("a non-zero request rate", |line| {
        line.split("Request Rate:")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.replace(',', "").parse::<f64>().ok())
            .is_some_and(|rate| rate > 0.0)
    });
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(0), "output tail: {tail}");
    assert_eq!(
        text.matches("\x1b[?1049h").count(),
        1,
        "output tail: {tail}"
    );
}

/// Native-contract cancellation proof (not literal oracle summary wording):
/// ctrl+c on the sweep page cancels the whole sweep: the running run stops,
/// later configurations never start, the terminal is restored once, and the
/// sweep exits with the cancellation code and its durable summary.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_cancels_a_sweep_from_the_sweep_page() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let mut run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 4000 --concurrency 1,2,4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --no-gpu-telemetry \
         --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_screen("Running run 1 of 3");
    wait_for_completed_requests(&h, 2);
    run.press(b"\x03");
    // Cancellation can settle and release the screen before the next frame
    // draws its transient toast. The final classification/summary, not a
    // timing-dependent frame, proves the request reached the sweep owner.
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(130), "output tail: {tail}");
    assert_eq!(
        text.matches("\x1b[?1049h").count(),
        1,
        "output tail: {tail}"
    );
    assert_eq!(
        text.matches("\x1b[?1049l").count(),
        1,
        "output tail: {tail}"
    );
    assert!(
        !text.contains("contains no trials"),
        "an unstarted configuration must not fail the aggregate: {tail}"
    );
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    assert!(
        after_screen.contains("(1 cancelled)")
            && after_screen.contains("2 planned runs not run")
            && after_screen.contains("Results saved to:"),
        "the cancelled sweep still leaves its summary: {after_screen}"
    );
    assert!(
        !after_screen.contains("All runs failed - cannot compute aggregate statistics"),
        "cancellation is not an all-failed execution: {after_screen}"
    );
}

/// An adaptive search under `--ui dashboard` runs as an open sweep plan:
/// proposals appear as cells, the run total reads "up to" the iteration
/// budget, and one screen spans every proposal.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_drives_an_adaptive_search_as_an_open_plan() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    // The protocol-v2 fixture planner (sibling `python`) proposes 3 then 5.
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let run = PtyRun::spawn_binary(
        &binary,
        &format!(
            "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 60 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 20 --output-tokens-stddev 0 --no-gpu-telemetry \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-max-iterations 2 --search-initial-points 1 --artifact-dir {}",
            h.mock.url,
            h.artifact_path().display()
        ),
    );
    // A completed search may restore the terminal before the harness samples it.
    run.wait_for_presented_screen("Sweep Progress");
    run.wait_for_presented_screen("of up to 2 proposals");
    run.wait_for_presented_screen("concurrency=3");
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(0), "output tail: {tail}");
    assert_eq!(
        text.matches("\x1b[?1049h").count(),
        1,
        "output tail: {tail}"
    );
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    assert!(
        after_screen.contains("Sweep results: 2 of 2 runs succeeded")
            && after_screen.contains("concurrency=3")
            && after_screen.contains("Results saved to:"),
        "the search leaves its summary: {after_screen}"
    );
}

/// A concurrency sweep under `--ui dashboard` keeps one screen across runs
/// and cooldowns: the sweep page opens first, `tab` shows the current run's
/// page titled with its sweep position, the alternate screen is entered once,
/// and the final sweep table prints after it is released.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_drives_a_concurrency_sweep_on_one_screen() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let mut run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 120 --concurrency 2,4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --no-gpu-telemetry \
         --parameter-sweep-cooldown-seconds 3 --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_screen("Sweep Progress");
    run.wait_for_screen("Cooldown");
    run.wait_for_screen("Running run 2 of 2");
    run.press(b"\t");
    run.wait_for_screen("Run 2 of 2 · concurrency=4");
    run.wait_for_screen("Real-Time Metrics");
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(0), "output tail: {tail}");
    assert_eq!(
        text.matches("\x1b[?1049h").count(),
        1,
        "output tail: {tail}"
    );
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    assert_eq!(
        after_screen.matches("output_token_throughput").count(),
        1,
        "the held sweep table prints once after the screen: {after_screen}"
    );
    assert!(
        after_screen.contains("Sweep results: 2 of 2 runs succeeded")
            && after_screen.contains("Results saved to:"),
        "the summary stays on the console: {after_screen}"
    );
}

/// Drive `aiperf profile --ui dashboard` in a real pseudo-terminal: the
/// dashboard takes the alternate screen and renders, keys reach it (`c` copies
/// logs over OSC 52), ctrl+c cancels gracefully through the profile signal
/// owner (clean partial export exits 0), and the terminal is restored before
/// the results print.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_in_a_pty_renders_handles_keys_and_restores_the_terminal() {
    dashboard_cancellation_restores_terminal(false).await;
}

#[cfg(unix)]
#[tokio::test]
async fn dashboard_external_sigint_presents_cancellation_before_restoring_terminal() {
    dashboard_cancellation_restores_terminal(true).await;
}

#[cfg(unix)]
async fn dashboard_cancellation_restores_terminal(external_signal: bool) {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let mut run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 400 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for(b"\x1b[?1049h", "the alternate screen");
    run.wait_for_screen("Real-Time Metrics");
    run.wait_for_screen("Live Concurrency");
    run.press(b"c");
    run.wait_for(b"\x1b]52;c;", "the OSC 52 clipboard copy");
    wait_for_completed_requests(&h, 2);
    if external_signal {
        run.interrupt();
    } else {
        run.press(b"\x03");
    }
    run.wait_for_presented_screen("Cancelling Benchmark");
    let (code, text) = run.finish();
    // A clean partial export exits 0. The artifact, not the process code,
    // proves that the signal actually cancelled the run mid-phase.
    assert_eq!(
        code,
        Some(0),
        "cancel exit code; output tail: {}",
        tail(&text)
    );
    assert!(
        ArtifactReader {
            dir: h.artifact_path().to_path_buf()
        }
        .was_cancelled(),
        "the signal must have cancelled the run mid-phase: {}",
        tail(&text)
    );
    let leave = text
        .rfind("\x1b[?1049l")
        .expect("left the alternate screen");
    // A cancel after the first profiled success prints the summary with its
    // cancellation notice; one before it prints the oracle's "No profile
    // results" exit error. Either is post-run output.
    let cancelled = text
        .find("The profile run was cancelled early")
        .or_else(|| text.find("No profile results to export"))
        .expect("post-run cancellation output");
    assert!(
        leave < cancelled,
        "terminal restored before the results print"
    );
    assert!(text[leave..].contains("\x1b[?25h"), "cursor shown again");
    assert!(text.contains("\x1b[?1000l"), "mouse capture disabled");
    assert!(
        text.contains("\x1b[?2026h"),
        "frames use synchronized output"
    );
}

/// End to end: with no GPU telemetry source, key `5` sends
/// `enable_live_gpu_telemetry`, the child rejects it, and the panel says why
/// instead of "Enabling live GPU telemetry..." forever.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_live_telemetry_rejection_shows_its_reason() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let mut run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 400 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --no-gpu-telemetry \
         --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_screen("Live Concurrency");
    run.press(b"5");
    run.wait_for_screen("Real-Time GPU Telemetry");
    run.wait_for_screen("Live GPU telemetry unavailable");
    wait_for_completed_requests(&h, 2);
    run.press(b"\x03");
    let (code, text) = run.finish();
    // A clean partial export exits 0. The artifact, not the process code,
    // proves that the signal actually cancelled the run mid-phase.
    assert_eq!(code, Some(0), "output tail: {}", tail(&text));
    assert!(
        ArtifactReader {
            dir: h.artifact_path().to_path_buf()
        }
        .was_cancelled(),
        "the signal must have cancelled the run mid-phase: {}",
        tail(&text)
    );
}

/// Collection-disabled realtime-dashboard mode must still request live mode on
/// key `5` so the panel shows the rejection reason instead of waiting forever.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_disabled_realtime_telemetry_rejection_shows_reason() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let config_dir = tempfile::tempdir().expect("config tempdir");
    let config_path = config_dir.path().join("disabled-realtime.yaml");
    let config = format!(
        "schemaVersion: '2.0'\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 400\n    prompts:\n      isl: 32\n      osl: 40\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 4\n      requests: 400\n  runtime:\n    ui: dashboard\n  gpu_telemetry:\n    enabled: false\n    collector: dcgm\n    mode: realtime_dashboard\n    metrics_file: null\n    urls: []\n",
        h.mock.url
    );
    std::fs::write(&config_path, config).expect("write disabled realtime config");
    let mut run = PtyRun::spawn(&format!(
        "profile --config {} --tokenizer builtin --artifact-dir {}",
        config_path.display(),
        h.artifact_path().display()
    ));
    run.wait_for_screen("Live Concurrency");
    run.press(b"5");
    run.wait_for_screen("Real-Time GPU Telemetry");
    run.wait_for_screen("Live GPU telemetry unavailable");
    wait_for_completed_requests(&h, 2);
    run.press(b"\x03");
    let (code, text) = run.finish();
    // A clean partial export exits 0. The artifact, not the process code,
    // proves that the signal actually cancelled the run mid-phase.
    assert_eq!(code, Some(0), "output tail: {}", tail(&text));
    assert!(
        ArtifactReader {
            dir: h.artifact_path().to_path_buf()
        }
        .was_cancelled(),
        "the signal must have cancelled the run mid-phase: {}",
        tail(&text)
    );
}

/// Authored realtime-dashboard mode starts active: key `5` must not hide the
/// existing GPU table behind an enabling status or request live mode again.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_configured_live_telemetry_keeps_existing_data_visible() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let dcgm = h.mock.dcgm_urls().join(" ");
    let initial_scrapes = h.mock.state.dcgm.scrape_count();
    let mut run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --gpu-telemetry dashboard {dcgm} --stats-interval 1 \
         --request-count 400 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_screen("Live Concurrency");
    let deadline = std::time::Instant::now()
        + crate::common::scaled_deadline(std::time::Duration::from_secs(60));
    while h.mock.state.dcgm.scrape_count() == initial_scrapes {
        assert!(
            std::time::Instant::now() < deadline,
            "no DCGM batch arrived before key 5"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    run.press(b"5");
    run.wait_for_screen("Real-Time GPU Telemetry");
    let (screen, _) = run.screen();
    assert!(
        !screen.contains("Enabling live GPU telemetry..."),
        "configured realtime mode must not show an enabling status: {screen}"
    );
    run.wait_for_screen("NVIDIA H200");
    let (screen, _) = run.screen();
    assert!(
        !screen.contains("Enabling live GPU telemetry..."),
        "the existing table stayed hidden behind an enabling status: {screen}"
    );
    wait_for_completed_requests(&h, 2);
    run.press(b"\x03");
    let (code, text) = run.finish();
    // A clean partial export exits 0. The artifact, not the process code,
    // proves that the signal actually cancelled the run mid-phase.
    assert_eq!(code, Some(0), "output tail: {}", tail(&text));
    assert!(
        ArtifactReader {
            dir: h.artifact_path().to_path_buf()
        }
        .was_cancelled(),
        "the signal must have cancelled the run mid-phase: {}",
        tail(&text)
    );
}

/// A run that fails before its terminal event (the child exits without
/// `run_terminal`) still hands the terminal back before the error prints.
#[cfg(target_os = "linux")]
#[tokio::test]
async fn dashboard_restores_the_terminal_when_the_run_fails_early() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 4000 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_screen("Live Concurrency");
    // Kill the engine child (not the parent): its stdout closes without a terminal event.
    let parent = run.child.id();
    // The engine may be spawned from any parent thread: scan every task.
    let children: Vec<i32> = std::fs::read_dir(format!("/proc/{parent}/task"))
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|task| std::fs::read_to_string(task.path().join("children")).ok())
        .flat_map(|list| {
            list.split_whitespace()
                .filter_map(|p| p.parse::<i32>().ok())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(!children.is_empty(), "found the engine child");
    for pid in children {
        // SAFETY: plain kill(2) of a child pid read from /proc.
        unsafe { libc::kill(pid, libc::SIGKILL) };
    }
    let (code, text) = run.finish();
    assert_ne!(code, Some(0), "a killed engine must fail the run");
    let leave = text
        .rfind("\x1b[?1049l")
        .expect("left the alternate screen");
    assert!(text[leave..].contains("\x1b[?25h"), "cursor shown again");
    assert!(text.contains("\x1b[?1000l"), "mouse capture disabled");
    let after = &text[leave..];
    assert!(
        after.contains("ERROR") || after.contains("rror"),
        "the failure is reported on the restored screen: {}",
        &after[..after.len().min(2000)]
    );
}

/// The live-view URL under `--ui dashboard`: `profile` starts the dashboard
/// *before* it binds the web surface, so the notice must reach the view's log
/// pane rather than the screen the view owns. A raw write there lands at the
/// cursor and corrupts the view, which repaints only the cells it believes
/// changed.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_draws_the_live_view_url_instead_of_writing_it_raw() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    // `--api-port 0` is invalid rather than an ephemeral-port shortcut, so a
    // free port is taken from the OS and released before the run asks for it.
    // A parallel test can take it in that window, so a refused bind retries a
    // fresh port rather than flaking.
    let mut attempt = 0;
    let (code, text) = loop {
        attempt += 1;
        let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback probe port");
        let port = probe.local_addr().expect("the probe's address").port();
        drop(probe);
        let run = PtyRun::spawn(&format!(
            "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --ui dashboard --request-count 40 --concurrency 2 --tokenizer builtin \
             --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 8 --output-tokens-stddev 0 --api-port {port} \
             --artifact-dir {}",
            h.mock.url,
            h.artifact_path().display()
        ));
        let (code, text) = run.finish();
        if code == Some(0) || attempt == 3 || !text.contains("bind the live web listener") {
            break (code, text);
        }
    };
    assert_eq!(code, Some(0), "exit; output tail: {}", tail(&text));
    assert!(
        text.contains("\x1b[?1049h"),
        "the dashboard opened; output tail: {}",
        tail(&text)
    );
    let (drawn, raw) = crate::pty::notice_writes(&text, "aiperf live view: ");
    assert_eq!(
        raw,
        0,
        "the live-view URL was written to the terminal while the dashboard owned it; \
         around the first raw write: {}",
        crate::pty::first_raw_notice_context(&text, "aiperf live view: ")
            .unwrap_or_else(|| "(no raw occurrence found)".to_owned())
    );
    assert!(
        drawn > 0,
        "the dashboard never drew the live-view URL in its log pane; output tail: {}",
        tail(&text)
    );
}

fn is_sweep_metric_tag(tag: &str) -> bool {
    ((tag.starts_with("effective_") || tag.starts_with("active_")) && tag != "effective_latency")
        || tag == "tokens_in_flight"
}

fn snapshot_metric_tags(snapshot: &serde_json::Value) -> std::collections::BTreeSet<String> {
    snapshot["frames"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|frame| frame["frame"] == "snapshot_part")
        .filter_map(|frame| frame["payload"]["view"]["metrics"].as_object())
        .flat_map(|metrics| metrics.values())
        .filter_map(|metric| metric["tag"].as_str().map(str::to_owned))
        .collect()
}

async fn fetch_live_snapshot(client: &reqwest::Client, port: u16) -> Option<serde_json::Value> {
    let redirect = client
        .get(format!("http://127.0.0.1:{port}/"))
        .send()
        .await
        .ok()?;
    let run_id = redirect
        .headers()
        .get(reqwest::header::LOCATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|location| location.strip_prefix("/runs/"))
        .map(str::to_owned)?;
    client
        .get(format!(
            "http://127.0.0.1:{port}/api/live/runs/{run_id}/snapshot"
        ))
        .send()
        .await
        .ok()?
        .json::<serde_json::Value>()
        .await
        .ok()
}

async fn fetch_sweep_snapshot(client: &reqwest::Client, port: u16) -> Option<serde_json::Value> {
    let redirect = client
        .get(format!("http://127.0.0.1:{port}/"))
        .send()
        .await
        .ok()?;
    let sweep_id = redirect
        .headers()
        .get(reqwest::header::LOCATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|location| location.strip_prefix("/sweeps/"))
        .map(str::to_owned)?;
    client
        .get(format!(
            "http://127.0.0.1:{port}/api/live/sweeps/{sweep_id}/snapshot"
        ))
        .send()
        .await
        .ok()?
        .json::<serde_json::Value>()
        .await
        .ok()
}

/// A polling API client observes the real profile child's committed results,
/// terminal snapshot, and exact artifact bytes before the post-complete hold
/// retires the listener. This covers the CLI → engine → publication → HTTP
/// boundary; the listener suite covers zero, one, and the default grace.
#[tokio::test]
async fn api_port_results_and_snapshot_remain_available_through_grace() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ttft: 20.0,
        itl: 5.0,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(1))
        .build()
        .expect("results client");
    let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .expect("a loopback probe port");
    let port = probe.local_addr().expect("the probe's address").port();
    drop(probe);
    let mut run = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --ui simple --request-count 2 --warmup-request-count 1 --concurrency 1 --workers-max 1 \
             --tokenizer builtin --synthetic-input-tokens-mean 32 \
             --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
             --output-tokens-stddev 0 --api-port {port}",
            h.mock.url
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", "1")],
    );
    let deadline = std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(45));
    let mut evidence = None;
    while std::time::Instant::now() < deadline {
        if matches!(run.try_wait(), Ok(Some(_))) {
            break;
        }
        let response = client
            .get(format!("http://127.0.0.1:{port}/api/results"))
            .send()
            .await;
        if let Ok(response) = response
            && response.status() == reqwest::StatusCode::OK
            && let Ok(status) = response.json::<serde_json::Value>().await
        {
            if status["status"] == "incomplete" {
                break;
            }
            if status["status"] == "complete" {
                let snapshot = fetch_live_snapshot(&client, port)
                    .await
                    .expect("terminal live snapshot");
                let listing = client
                    .get(format!("http://127.0.0.1:{port}/api/results/list"))
                    .send()
                    .await
                    .expect("artifact listing")
                    .json::<serde_json::Value>()
                    .await
                    .expect("listing JSON");
                let response = client
                    .get(format!(
                        "http://127.0.0.1:{port}/api/results/files/profile_export_aiperf.json"
                    ))
                    .send()
                    .await
                    .expect("artifact download");
                assert_eq!(response.status(), reqwest::StatusCode::OK);
                assert_eq!(response.headers()["content-type"], "application/json");
                assert_eq!(
                    response.headers()["x-filename"],
                    "profile_export_aiperf.json"
                );
                assert_eq!(
                    response.headers()["content-disposition"],
                    "attachment; filename=\"profile_export_aiperf.json\""
                );
                assert!(!response.headers().contains_key("content-encoding"));
                let downloaded = response.bytes().await.expect("artifact bytes");
                let on_disk = std::fs::read(h.artifact_path().join("profile_export_aiperf.json"))
                    .expect("committed report");
                assert_eq!(downloaded.as_ref(), on_disk.as_slice());
                let traversal = client
                    .get(format!(
                        "http://127.0.0.1:{port}/api/results/files/..%2F..%2Fetc%2Fpasswd"
                    ))
                    .send()
                    .await
                    .expect("traversal response");
                assert_eq!(traversal.status(), reqwest::StatusCode::BAD_REQUEST);
                evidence = Some((status, snapshot, listing));
                break;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let result = run.finish();
    assert!(result.success(), "profile failed: {}", result.output());
    let (status, snapshot, listing) = evidence.unwrap_or_else(|| {
        panic!(
            "no committed results observed over HTTP: {}",
            result.output()
        )
    });
    assert_eq!(status["status"], "complete");
    assert!(status["results"].is_object());
    assert!(
        status["results"]["results"]["warmup_records"]
            .as_array()
            .is_some_and(|records| !records.is_empty()),
        "the real warmup run exported warmup records"
    );
    let phase_records = status["results"]["results"]["phase_records"]
        .as_array()
        .expect("real warmup and profiling phase records");
    assert!(
        phase_records
            .iter()
            .any(|phase| phase["phase_kind"] == "warmup")
    );
    assert!(
        phase_records
            .iter()
            .any(|phase| phase["phase_kind"] == "profiling")
    );
    assert!(
        snapshot.to_string().contains("finalized"),
        "terminal snapshot was not published"
    );
    assert_eq!(listing["ready"], true);
    assert!(
        listing["files"]
            .as_array()
            .is_some_and(|files| !files.is_empty())
    );
    assert!(
        std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err(),
        "the listener closed after the post-complete hold"
    );
}

/// Two real profile processes retain independent results listeners and artifact
/// roots through publication, including negotiated downloads and error headers.
#[tokio::test]
async fn two_trial_api_port_results_listeners_serve_independent_process_artifacts() {
    let mut trials = Vec::new();
    for (request_count, output_tokens) in [(2_u32, 8_u32), (3_u32, 13_u32)] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            ttft: 20.0,
            itl: 5.0,
            workers: 1,
            ..MockServerConfig::default()
        })
        .await;
        let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback probe port");
        let port = probe.local_addr().expect("the probe's address").port();
        drop(probe);
        let run = h.spawn_env(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --ui simple --request-count {request_count} --warmup-request-count 1 \
                 --concurrency 1 --workers-max 1 --tokenizer builtin \
                 --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
                 --output-tokens-mean {output_tokens} --output-tokens-stddev 0 --api-port {port}",
                h.mock.url
            ),
            &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", "1")],
        );
        trials.push((h, port, run, u64::from(request_count)));
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(std::time::Duration::from_secs(2))
        .build()
        .expect("two-trial results client");
    let deadline = std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(90));
    let mut complete = [false, false];
    while std::time::Instant::now() < deadline && !complete.iter().all(|done| *done) {
        for index in 0..trials.len() {
            if complete[index] {
                continue;
            }
            let (h, port, run, expected) = &mut trials[index];
            if matches!(run.try_wait(), Ok(Some(_))) {
                continue;
            }
            let response = client
                .get(format!("http://127.0.0.1:{port}/api/results"))
                .send()
                .await;
            if let Ok(response) = response
                && response.status() == reqwest::StatusCode::OK
                && let Ok(status) = response.json::<serde_json::Value>().await
                && status["status"] == "complete"
            {
                assert_eq!(
                    status["results"]["results"]["successful_request_count"], *expected,
                    "the served status carries this trial's own successful total"
                );
                let phase_records = status["results"]["results"]["phase_records"]
                    .as_array()
                    .expect("warmup and profiling phase records");
                assert_eq!(phase_records.len(), 2);
                for (phase_kind, expected_count) in [("warmup", 1), ("profiling", *expected)] {
                    let phase = phase_records
                        .iter()
                        .find(|phase| phase["phase_kind"] == phase_kind)
                        .unwrap_or_else(|| panic!("missing {phase_kind} phase record"));
                    assert_eq!(phase["successful_request_count"], expected_count);
                }
                let report_path = h.artifact_path().join("profile_export_aiperf.json");
                let on_disk = std::fs::read(&report_path).expect("committed trial report");
                let report: serde_json::Value =
                    serde_json::from_slice(&on_disk).expect("trial report JSON");
                assert_eq!(
                    report["request_count"]["avg"].as_f64(),
                    Some(*expected as f64),
                    "the committed report carries this trial's own profiling request total"
                );
                assert_eq!(
                    report["warmup_metrics"]["request_count"]["avg"].as_f64(),
                    Some(1.0),
                    "the committed report carries this trial's own warmup request total"
                );
                let downloaded = client
                    .get(format!(
                        "http://127.0.0.1:{port}/api/results/files/profile_export_aiperf.json"
                    ))
                    .send()
                    .await
                    .expect("trial artifact download")
                    .bytes()
                    .await
                    .expect("trial artifact bytes");
                assert_eq!(downloaded.as_ref(), on_disk.as_slice());
                if index == 0 {
                    let gzip = client
                        .get(format!(
                            "http://127.0.0.1:{port}/api/results/files/profile_export_aiperf.json"
                        ))
                        .header(reqwest::header::ACCEPT_ENCODING, "gzip")
                        .send()
                        .await
                        .expect("gzip artifact download");
                    assert_eq!(gzip.status(), reqwest::StatusCode::OK);
                    assert_eq!(gzip.headers()["content-encoding"], "gzip");
                    let compressed = gzip.bytes().await.expect("gzip artifact bytes");
                    assert!(compressed.starts_with(&[0x1f, 0x8b]), "gzip magic bytes");
                    let rejected = client
                        .get(format!(
                            "http://127.0.0.1:{port}/api/results/files/profile_export_aiperf.json"
                        ))
                        .header(reqwest::header::ACCEPT_ENCODING, "identity;q=0")
                        .send()
                        .await
                        .expect("unacceptable encoding response");
                    assert_eq!(rejected.status(), reqwest::StatusCode::NOT_ACCEPTABLE);
                }
                complete[index] = true;
            }
        }
        if !complete.iter().all(|done| *done) {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }
    for (index, (h, port, run, _)) in trials.into_iter().enumerate() {
        let result = run.finish();
        assert!(
            complete[index],
            "trial {index} had no HTTP result: {}",
            result.output()
        );
        assert!(
            result.success(),
            "trial {index} failed: {}",
            result.output()
        );
        assert!(
            std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err(),
            "trial {index} listener closed after its post-complete hold"
        );
        drop(h);
    }
}

/// One CLI process owns one sweep listener across both `--num-profile-runs`
/// trials. Its terminal snapshot remains pollable during the post-complete
/// hold, while the per-run results routes remain honestly absent on the sweep
/// subject. The two on-disk reports prove that the trials did not share or
/// overwrite one another's results.
#[tokio::test]
async fn one_process_num_profile_runs_api_port_serves_two_trial_terminal_through_grace() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ttft: 20.0,
        itl: 5.0,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(1))
        .build()
        .expect("multi-run sweep client");
    let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
        .expect("a loopback probe port");
    let port = probe.local_addr().expect("the probe's address").port();
    drop(probe);
    let mut run = h.spawn_env(
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --ui simple --request-count 2 --warmup-request-count 1 --concurrency 1 \
             --workers-max 1 --tokenizer builtin --synthetic-input-tokens-mean 32 \
             --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
             --output-tokens-stddev 0 --num-profile-runs 2 --api-port {port}",
            h.mock.url
        ),
        &[("AIPERF_API_SERVER_POST_COMPLETE_GRACE", "3")],
    );
    let deadline = std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(90));
    let mut terminal_snapshot = None;
    let mut results_status = None;
    while std::time::Instant::now() < deadline {
        let Some(snapshot) = fetch_sweep_snapshot(&client, port).await else {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            continue;
        };
        let view = snapshot["frames"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|frame| frame["frame"] == "snapshot_part")
            .map(|frame| &frame["payload"]["view"]);
        let Some(view) = view else {
            continue;
        };
        let trials = view["trials"].as_object().expect("sweep trials object");
        if view["finished"] == true
            && trials.len() == 2
            && trials
                .values()
                .all(|trial| trial["state"] == "terminal" && trial["outcome"] == "succeeded")
        {
            assert!(
                matches!(run.try_wait(), Ok(None)),
                "the multi-run process exited before its terminal hold could be polled"
            );
            results_status = Some(
                client
                    .get(format!("http://127.0.0.1:{port}/api/results"))
                    .send()
                    .await
                    .expect("the results refusal is observable during the terminal hold")
                    .status(),
            );
            terminal_snapshot = Some(snapshot);
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    let result = run.finish();
    assert!(
        result.success(),
        "multi-run profile failed: {}",
        result.output()
    );
    let terminal_snapshot = terminal_snapshot.unwrap_or_else(|| {
        panic!(
            "no two-trial terminal sweep snapshot was observable during the hold: {}",
            result.output()
        )
    });
    assert_eq!(results_status, Some(reqwest::StatusCode::NOT_FOUND));
    let view = terminal_snapshot["frames"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|frame| frame["frame"] == "snapshot_part")
        .map(|frame| &frame["payload"]["view"])
        .expect("terminal sweep view");
    assert_eq!(view["meta"]["phase"], "succeeded");
    assert_eq!(view["trials"].as_object().expect("two trials").len(), 2);
    for (trial, expected) in [("run_0001", 2.0), ("run_0002", 2.0)] {
        let report_path = h
            .artifact_path()
            .join("profile_runs")
            .join(trial)
            .join("aiperf-v2.json");
        let report: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&report_path).expect("committed per-trial report"),
        )
        .expect("per-trial report JSON");
        assert_eq!(
            report["metrics"]["request_count"]["series"][0]["stats"]["total"].as_f64(),
            Some(expected),
            "{} did not retain its own request total",
            report_path.display()
        );
    }
    assert!(
        std::net::TcpStream::connect((std::net::Ipv4Addr::LOCALHOST, port)).is_err(),
        "the multi-run listener closed after its post-complete hold"
    );
}

/// The API-port browser consumes the same result-map projection as every other
/// live subscriber. A simple UI therefore publishes no sweep rows, while both
/// authoritative final JSON exports retain them. The HTTP snapshot carries the
/// exact frames sent to a WebSocket subscriber, so this inspects the browser's
/// actual payload rather than a plan-only proxy.
#[tokio::test]
async fn api_port_simple_live_view_omits_sweeps_but_final_exports_keep_them() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ttft: 20.0,
        itl: 5.0,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(1))
        .build()
        .expect("live-view client");

    let mut attempt = 0;
    let (result, live_snapshot) = loop {
        attempt += 1;
        let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback probe port");
        let port = probe.local_addr().expect("the probe's address").port();
        drop(probe);
        let mut run = h.spawn(&format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --ui simple --benchmark-duration 8 --concurrency 2 --workers-max 1 \
             --tokenizer builtin --synthetic-input-tokens-mean 32 \
             --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
             --output-tokens-stddev 0 --stats-interval 1 --api-port {port}",
            h.mock.url
        ));
        let deadline =
            std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(30));
        let mut live_snapshot = None;
        while std::time::Instant::now() < deadline {
            if matches!(run.try_wait(), Ok(Some(_))) {
                break;
            }
            let Some(snapshot) = fetch_live_snapshot(&client, port).await else {
                tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                continue;
            };
            if snapshot_metric_tags(&snapshot).contains("request_latency") {
                live_snapshot = Some(snapshot);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        let result = run.finish();
        if live_snapshot.is_some()
            || attempt == 3
            || !result.output().contains("bind the live web listener")
        {
            break (result, live_snapshot);
        }
    };
    let live_snapshot = live_snapshot.unwrap_or_else(|| {
        panic!(
            "no populated live snapshot before the run ended:\n{}",
            result.output()
        )
    });
    assert!(result.success(), "profile failed: {}", result.output());
    let live_tags = snapshot_metric_tags(&live_snapshot);
    let live_sweeps: Vec<_> = live_tags
        .iter()
        .filter(|tag| is_sweep_metric_tag(tag))
        .collect();
    assert!(
        live_sweeps.is_empty(),
        "simple/API live payload carried sweep rows {live_sweeps:?}; tags: {live_tags:?}"
    );

    let native = result.artifacts.native_json();
    assert!(
        native["metrics"].get("effective_concurrency").is_some(),
        "native final export lost sweep rows: {native:#?}"
    );
    let v1_export = result.artifacts.json();
    assert!(
        v1_export.get("effective_concurrency").is_some(),
        "v1 final export lost sweep rows: {v1_export:#?}"
    );
}

/// Dashboard mode is the positive live-sweep control for the simple/API case.
/// Drive it through a real pseudo-terminal while the browser's HTTP snapshot
/// proves that the same run-scoped stream still carries sweep-line metrics.
#[cfg(unix)]
#[tokio::test]
async fn api_port_dashboard_live_view_keeps_sweeps() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ttft: 20.0,
        itl: 5.0,
        workers: 1,
        ..MockServerConfig::default()
    })
    .await;
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(std::time::Duration::from_secs(1))
        .build()
        .expect("live-view client");

    let mut attempt = 0;
    let (code, text, live_snapshot) = loop {
        attempt += 1;
        let probe = std::net::TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, 0))
            .expect("a loopback probe port");
        let port = probe.local_addr().expect("the probe's address").port();
        drop(probe);
        let run = PtyRun::spawn(&format!(
            "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --ui dashboard --benchmark-duration 8 --concurrency 2 --workers-max 1 \
             --tokenizer builtin --synthetic-input-tokens-mean 32 \
             --synthetic-input-tokens-stddev 0 --output-tokens-mean 8 \
             --output-tokens-stddev 0 --stats-interval 1 --api-port {port} \
             --artifact-dir {}",
            h.mock.url,
            h.artifact_path().display()
        ));
        let deadline =
            std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(30));
        let mut live_snapshot = None;
        while std::time::Instant::now() < deadline {
            if let Some(snapshot) = fetch_live_snapshot(&client, port).await
                && snapshot_metric_tags(&snapshot).contains("effective_concurrency")
            {
                live_snapshot = Some(snapshot);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        let (code, text) = run.finish();
        if live_snapshot.is_some() || attempt == 3 || !text.contains("bind the live web listener") {
            break (code, text, live_snapshot);
        }
    };
    assert_eq!(code, Some(0), "exit; output tail: {}", tail(&text));
    let live_snapshot = live_snapshot.unwrap_or_else(|| {
        panic!(
            "no dashboard live snapshot carried effective_concurrency: {}",
            tail(&text)
        )
    });
    let live_tags = snapshot_metric_tags(&live_snapshot);
    assert!(
        live_tags.contains("request_latency") && live_tags.contains("effective_concurrency"),
        "dashboard/API live payload lost sweep rows; tags: {live_tags:?}"
    );
}

/// `--ui simple` on a terminal: the phase row carries request progress and the
/// oracle-derived request rate from typed `phase_progress`, on the main screen
/// (no alternate screen), and the results print after the rows.
#[cfg(unix)]
#[tokio::test]
async fn simple_mode_in_a_pty_shows_phase_progress_with_rate() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui simple --benchmark-duration 8 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --no-gpu-telemetry \
         --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    let deadline = std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(90));
    loop {
        let (screen, is_alternate) = run.screen();
        assert!(
            !is_alternate,
            "simple mode never takes the alternate screen"
        );
        let row = screen
            .lines()
            .find(|line| line.contains("phase profiling") && line.contains(" req/s"));
        if let Some(row) = row {
            assert!(row.contains(" requests"), "{row}");
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for the phase row with a rate; screen:\n{screen}"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(0), "output tail: {tail}");
    assert!(!text.contains("\x1b[?1049h"), "output tail: {tail}");
    assert!(text.contains("Request Latency"), "output tail: {tail}");
}

/// A `--ui simple` sweep interrupted during its second configuration exits
/// 130 and aggregates only the configurations that ran (the oracle returns
/// the results so far); configurations that never started do not fail the
/// aggregate.
#[cfg(unix)]
#[tokio::test]
async fn simple_mode_cancelled_sweep_aggregates_only_what_ran() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 5.0,
        itl: 1.0,
        ..MockServerConfig::default()
    })
    .await;
    let run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui simple --request-count 600 --concurrency 1,2,4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --no-gpu-telemetry \
         --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    // Interrupt the second configuration's run once it is underway (a signal
    // between runs is covered by the dashboard cooldown test).
    let second = h.artifact_path().join("concurrency_2/logs/aiperf.log");
    let deadline = std::time::Instant::now() + scaled_deadline(std::time::Duration::from_secs(90));
    while !second.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "the second configuration never started; screen:\n{}",
            run.screen().0
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    // The first configuration has finished; wait for the second
    // configuration's own records so the cancel is post-dispatch.
    wait_for_completed_requests(&h, 2);
    run.interrupt();
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(130), "output tail: {tail}");
    assert!(!text.contains("contains no trials"), "output tail: {tail}");
    // Every file under the artifact root, relative to it.
    fn files(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) {
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                files(root, &path, out);
            } else if let Ok(relative) = path.strip_prefix(root) {
                out.push(relative.display().to_string());
            }
        }
    }
    let mut tree = Vec::new();
    files(h.artifact_path(), h.artifact_path(), &mut tree);
    tree.sort();
    assert!(
        tree.iter().any(|path| path.starts_with("sweep_aggregate/")),
        "the sweep aggregate is written; artifacts: {tree:#?}; output tail: {tail}"
    );
    assert!(
        !tree.iter().any(|path| path.starts_with("concurrency_4")),
        "the configuration after the cancel never ran; artifacts: {tree:#?}"
    );
}

/// Adaptive windows in a multi-run stay scoped to their run across the shared
/// screen session: on the second run the adaptive page shows that run's phase
/// (`Run 2 · base · trial 2 · profiling`), not the first run's windows.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_scopes_adaptive_windows_to_each_run_of_a_multi_run() {
    let mut cfg = MockServerConfig {
        no_tokenizer: true,
        ttft: 15.0,
        itl: 2.0,
        ttft_concurrency_quad_ms: 0.4,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        ..MockServerConfig::default()
    };
    cfg.workers = 1;
    let h = AIPerfHarness::new_with(cfg).await;
    let config = h.artifact_path().join("adaptive_multirun.yaml");
    std::fs::create_dir_all(h.artifact_path()).expect("artifact dir");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {DEFAULT_MODEL}\n  endpoint:\n    url: {}\n    type: chat\n    streaming: true\n  dataset:\n    type: synthetic\n    entries: 1000\n    prompts:\n      isl: 32\n      osl: 8\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 8\n      duration: 8.0\n      adaptive_scale:\n        enabled: true\n        control_variable: concurrency\n        min_concurrency: 1\n        assessment_period: 1.0\n        min_completed_requests: 1\n        sustain_duration: 3.0\n        strategy:\n          type: ramp_until_fail\n          step_policy: sla_margin\n          base_step: 3\n          max_step_multiplier: 1\n      sla:\n        request_latency:\n          p95:\n            le: 100\n",
            h.mock.url
        ),
    )
    .expect("write adaptive config");
    let mut run = PtyRun::spawn(&format!(
        "profile --config {} --extra-inputs ignore_eos:true --workers-max 1 --ui dashboard \
         --num-profile-runs 2 --tokenizer builtin --no-gpu-telemetry --artifact-dir {}",
        config.display(),
        h.artifact_path().display()
    ));
    run.wait_for_dashboard("Running run 2 of 2");
    // The sweep page keeps focus; tab reaches the adaptive page from it.
    run.press(b"\t");
    run.wait_for_dashboard("Measurement Intervals");
    run.wait_for_dashboard("Run 2 · base · trial 2 · profiling");
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(0), "output tail: {tail}");
    assert_eq!(
        text.matches("\x1b[?1049h").count(),
        1,
        "output tail: {tail}"
    );
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    // A run whose phase ends mid-window (a loaded host) has no outcome line;
    // any outcome must survive the screen closing.
    assert!(
        after_screen.contains("Adaptive scale (profiling): "),
        "the runs' adaptive outcomes stay on the console: {after_screen}"
    );
}

/// ctrl+c during a dashboard sweep's cooldown stops the sweep but keeps what
/// ran: exit 130, and the summary and artifact path stay on the console.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_cancel_during_a_cooldown_keeps_the_results() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 5.0,
        itl: 1.0,
        ..MockServerConfig::default()
    })
    .await;
    let mut run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 20 --concurrency 1,2,4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --no-gpu-telemetry \
         --parameter-sweep-cooldown-seconds 60 --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_dashboard("Cooldown");
    run.press(b"\x03");
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(130), "output tail: {tail}");
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    assert!(
        after_screen
            .contains("Sweep results: 1 of 1 runs succeeded — cancelled; 2 planned runs not run")
            && after_screen.contains("Results saved to:"),
        "the cancelled sweep leaves its summary: {after_screen}"
    );
}

/// ctrl+c during an adaptive search's cooldown stops the search gracefully:
/// exit 130, the terminal restored, and the summary and artifact path left on
/// the console (the search's runtime threads leave the signal to the owner).
#[cfg(unix)]
#[tokio::test]
async fn dashboard_cancel_during_an_adaptive_search_keeps_the_results() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 5.0,
        itl: 1.0,
        ..MockServerConfig::default()
    })
    .await;
    let (_fixture, binary) = crate::adaptive_fixture::installed_adaptive_fixture(&[3, 5]);
    let mut run = PtyRun::spawn_binary(
        &binary,
        &format!(
            "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 20 --concurrency 4 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 8 --output-tokens-stddev 0 --no-gpu-telemetry \
         --num-profile-runs 2 --profile-run-cooldown-seconds 60 \
         --search-space phases.profiling.concurrency:1,8:int \
         --search-metric output_token_throughput --search-direction maximize \
         --search-max-iterations 2 --search-initial-points 1 --artifact-dir {}",
            h.mock.url,
            h.artifact_path().display()
        ),
    );
    run.wait_for_dashboard("Cooldown");
    run.press(b"\x03");
    let (code, text) = run.finish();
    let tail = tail(&text);
    assert_eq!(code, Some(130), "output tail: {tail}");
    let after_screen = text.rsplit("\x1b[?1049l").next().unwrap_or_default();
    assert!(
        text.contains("\x1b[?1049l"),
        "screen restored; output tail: {tail}"
    );
    assert!(
        after_screen.contains("runs succeeded") && after_screen.contains("Results saved to:"),
        "the cancelled search leaves its summary: {after_screen}"
    );
    assert!(
        !after_screen.contains("All runs failed - cannot compute aggregate statistics"),
        "an interrupted first cell is cancellation, not an all-failed execution: {after_screen}"
    );
    // The interrupted point (one of its two trials ran) is not journaled as an
    // outcome, so a resume measures it again.
    let journal =
        std::fs::read_to_string(h.artifact_path().join("adaptive_search/planner.journal"))
            .expect("planner journal");
    assert!(
        journal.contains("\"suggestion_accepted\"") && !journal.contains("\"outcome_recorded\""),
        "an interrupted point is left for resume: {journal}"
    );
}

/// A local `--dispatch centralized` run with several workers shows its live
/// state on the dashboard: the run page's metrics and a non-zero request rate
/// come from the shards' live updates through the centralized live driver.
#[cfg(unix)]
#[tokio::test]
async fn dashboard_shows_live_state_for_a_local_centralized_run() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ttft: 20.0,
        itl: 5.0,
        ..MockServerConfig::default()
    })
    .await;
    let run = PtyRun::spawn(&format!(
        "profile --model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --ui dashboard --request-count 600 --concurrency 8 --workers-max 4 \
         --dispatch centralized --stats-interval 1 --tokenizer builtin \
         --synthetic-input-tokens-mean 32 --synthetic-input-tokens-stddev 0 \
         --output-tokens-mean 40 --output-tokens-stddev 0 --no-gpu-telemetry \
         --artifact-dir {}",
        h.mock.url,
        h.artifact_path().display()
    ));
    run.wait_for_dashboard("Req Latency");
    run.wait_for_line("a non-zero request rate", |line| {
        line.split("Request Rate:")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.replace(',', "").parse::<f64>().ok())
            .is_some_and(|rate| rate > 0.0)
    });
    let (code, text) = run.finish();
    assert_eq!(code, Some(0), "output tail: {}", tail(&text));
}
