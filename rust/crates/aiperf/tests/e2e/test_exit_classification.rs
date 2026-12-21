// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native exit-classification pins for the startup/crash matrix.
//!
//! Each pin names its oracle contrast at the pinned ai-dynamo/aiperf
//! @ 62510dc2b:
//!
//! - Unknown argv flag: oracle exits 1 (cyclopts `Error` panel); native exits
//!   2 (clap) under the deliberate usage-error policy.
//! - Tokenizer load crash: oracle exits 1 WITH a long multi-frame Python
//!   traceback (151-237 lines, environment-dependent); native exits 1 with a
//!   clean `preparation_failed` line, following the oracle's own
//!   no-traceback-for-user-errors principle that the oracle's tokenizer path
//!   violates.
//! - Config-v2 inspect/parse failure: both sides exit 1 with a clean
//!   message; the native shape is pinned here.
//! - `--auto-plot`: the oracle's local single-run callback is dead code (the
//!   SystemController `@on_stop` hook `os._exit`s before the callback block —
//!   Oracle defect, not ported).
//!   The native fires the plot delegation after a successful run; its
//!   failure policy (downgrade vs fatal under `--plot-required`) is pinned
//!   here with `AIPERF_PYTHON=""` forcing a deterministic delegation
//!   failure on any host.
//!
//! SIGINT/SIGTERM mid-run (130/143 with partial summaries,
//! cancellation) are pinned in `test_ctrl_c_cancellation.rs`. SIGKILL
//! record durability (oracle streams records into the canonical
//! `profile_export.jsonl` from run start; the native default exact-fold path
//! streams them into hidden per-shard `.shard-<id>/profile_export.jsonl`
//! staging files, concatenated into the canonical path only at finalize — so
//! an abrupt kill retains full 8 KiB blocks per shard minus an unflushed
//! tail, with no recovery/merge step) is deliberately NOT pinned here, so the
//! current behavior is not cemented.

use crate::common;
use axum::{Router, routing::get};
use common::*;

async fn large_metrics_server() -> (
    String,
    std::sync::Arc<std::sync::atomic::AtomicUsize>,
    tokio::task::JoinHandle<()>,
) {
    let hits = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let response_hits = hits.clone();
    let app = Router::new().route(
        "/metrics",
        get(move || {
            let response_hits = response_hits.clone();
            async move {
                let hit = response_hits.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let description = if hit == 0 {
                    "small initial description".to_owned()
                } else {
                    format!("growing description {hit} {}", "x".repeat(2 * 1024 * 1024))
                };
                format!(
                    "# HELP requests_total {description}\n# TYPE requests_total counter\nrequests_total 1\n# HELP gauge {description}\n# TYPE gauge gauge\ngauge 1\n"
                )
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/metrics", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (url, hits, task)
}

/// An unrecognized argv flag is a clap usage
/// error — exit 2 with the usage block on stderr, nothing on stdout. The
/// oracle exits 1 with a cyclopts panel for the same input; the native 2 is
/// the policy (`dispatch::error_exit_code`: usage errors → 2).
#[tokio::test]
async fn unknown_flag_exits_2_with_usage() {
    let h = AIPerfHarness::new().await;
    let r = h.run_no_server("profile --definitely-not-a-real-flag");
    assert_eq!(
        r.exit_code, 2,
        "an unknown argv flag must be a usage error (exit 2); stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("error: unexpected argument '--definitely-not-a-real-flag' found"),
        "stderr must carry the clap rejection; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("Usage: aiperf profile"),
        "stderr must carry the usage block; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stdout.is_empty(),
        "a parse-level refusal writes nothing to stdout; stdout:\n{}",
        r.stdout
    );
}

/// The whole argv-shape refusal class exits 2 natively,
/// where the locked oracle (cyclopts 4.23.2, `ai-dynamo/aiperf@62510dc2b`)
/// exits 1 for every one of these inputs — its only parse-error exit is
/// `sys.exit(1)` (`cyclopts/core.py:1858`), and the pinned cyclopts has no
/// `sys.exit(2)` at all. (The oracle application still exits 2 at four
/// checks reachable from its CLI — two `config` arms and two in the
/// delegated `analyze` leaves — and the native agrees on all four, so those
/// are parity rather than divergence.) The split is the
/// ratified exit-code policy (a recorded divergence from the oracle), so this pin covers
/// the class rather than the unknown-flag arm alone: unknown command,
/// unknown root flag, unknown option, and a missing option value. The
/// malformed-value arm lives in `native_profile_endpoint_options.rs`
/// (`extra_inputs_invalid_brace_prefixed_json_refuses`); the file-content
/// contrast is pinned separately at exit 1 on both sides
/// (`missing_config_file_exits_1_clean`). An argv `--concurrency 0` is the
/// same usage class (`cli_zero_concurrency_is_a_usage_error_exit_2`); only a
/// Config-v2 zero keeps exit 1 (`config_v2_zero_concurrency_exits_1_before_execution`
/// and the closed-stderr witness below). Arm 3 deliberately repeats
/// `unknown_flag_exits_2_with_usage` so the class is readable in one place.
#[tokio::test]
async fn argv_shape_refusals_exit_2_across_the_usage_class() {
    let h = AIPerfHarness::new().await;
    for (argv, needle) in [
        (
            "definitely-not-a-command",
            "unknown command `definitely-not-a-command`",
        ),
        (
            "--definitely-not-a-real-flag",
            "unknown option `--definitely-not-a-real-flag`",
        ),
        (
            "profile --definitely-not-a-real-flag",
            "error: unexpected argument '--definitely-not-a-real-flag' found",
        ),
        ("profile --concurrency", "a value is required for"),
        (
            "profile --model mock-model --tokenizer builtin --dry-run --dry-run-clock bogus",
            "--dry-run-clock must be `sim` or `real`",
        ),
    ] {
        let r = h.run_no_server(argv);
        assert_eq!(
            r.exit_code, 2,
            "`aiperf {argv}` is an argv-shape refusal and must exit 2; stderr:\n{}",
            r.stderr
        );
        assert!(
            r.stderr.contains(needle),
            "`aiperf {argv}` must name the refusal (`{needle}`); stderr:\n{}",
            r.stderr
        );
        assert!(
            r.stdout.is_empty(),
            "`aiperf {argv}` writes nothing to stdout; stdout:\n{}",
            r.stdout
        );
    }
}

/// Declared argv domains are usage errors through the actual dispatch process,
/// including both positions of a non-finite list element. No endpoint is used.
#[tokio::test]
async fn argv_domain_refusals_exit_2_before_execution() {
    let h = AIPerfHarness::new().await;
    for (suffix, needle) in [
        (
            "--request-count 0",
            "--request-count must contain positive values",
        ),
        (
            "--prefill-concurrency 0",
            "--prefill-concurrency must contain positive values",
        ),
        (
            "--num-conversations 0",
            "--num-conversations must contain positive values",
        ),
        ("--num-users 0", "--num-users must contain positive values"),
        (
            "--benchmark-duration 0",
            "--benchmark-duration must contain positive values",
        ),
        ("--request-rate 0", "--request-rate must be positive"),
        (
            "--audio-depths 0",
            "--audio-depths must contain positive values",
        ),
        (
            "--audio-sample-rates 0",
            "--audio-sample-rates must contain finite positive values",
        ),
        (
            "--audio-num-channels 3",
            "--audio-num-channels must be 1 or 2",
        ),
        (
            "--trace-session-sample-ratio 2",
            "--trace-session-sample-ratio must be in (0, 1]",
        ),
        (
            "--max-idle-gap-cap-seconds 0",
            "--max-idle-gap-cap-seconds must be finite and positive",
        ),
        (
            "--replay-speedup=-1",
            "--replay-speedup must be finite and positive",
        ),
        (
            "--agent-arrival-rate-scale=-1",
            "--agent-arrival-rate-scale must be finite and positive",
        ),
        (
            "--inter-turn-delay-cap-seconds=-1",
            "outside the finite non-negative range",
        ),
        ("--agent-salt bogus", "--agent-salt:"),
        ("--agent-execution-nonce bogus", "--agent-execution-nonce:"),
        (
            "--network-latency-mean=-1",
            "--network-latency-mean must be finite and non-negative",
        ),
        (
            "--network-latency-ping-interval 0",
            "--network-latency-ping-interval must be finite and positive",
        ),
        ("--slice-duration inf", "--slice-duration must be finite"),
        (
            "--otel-flush-interval-seconds inf",
            "--otel-flush-interval-seconds must be finite",
        ),
        (
            "--benchmark-duration inf,1",
            "native profile numeric values requires a finite number",
        ),
        (
            "--benchmark-duration 1,inf",
            "native profile numeric values requires a finite number",
        ),
        (
            "--request-rate inf,1",
            "native profile numeric values requires a finite number",
        ),
        (
            "--request-rate 1,inf",
            "native profile numeric values requires a finite number",
        ),
        ("--isl inf,1", "--isl got inf"),
        ("--isl 1,inf", "--isl got inf"),
        (
            "--warmup-request-count 1 --warmup-concurrency 0",
            "--warmup-concurrency must be >= 1",
        ),
        (
            "--warmup-request-count 1 --warmup-prefill-concurrency 0",
            "--warmup-prefill-concurrency must be >= 1",
        ),
        (
            "--warmup-request-count 0",
            "--warmup-request-count must be >= 1",
        ),
        (
            "--num-warmup-sessions 0",
            "--num-warmup-sessions must be >= 1",
        ),
        (
            "--variant a:concurrency=1",
            "--variant requires at least two scenarios",
        ),
        (
            "--variant a:concurrency=1 --variant b:concurrency=2 --concurrency 1,2",
            "--variant conflicts with magic-list",
        ),
    ] {
        let argv = format!("profile --model m --url http://127.0.0.1:9 {suffix}");
        let r = h.run_no_server(&argv);
        assert_eq!(r.exit_code, 2, "{argv}: {}", r.stderr);
        assert!(r.stderr.contains(needle), "{argv}: {}", r.stderr);
        assert!(r.stdout.is_empty(), "{argv}: {}", r.stdout);
        assert!(
            !r.stderr.contains("preparation_failed"),
            "{argv}: {}",
            r.stderr
        );
    }
}

/// An argv `--concurrency 0` is decided from argv alone, so it is a usage
/// error (exit 2; `docs/rust/reference/cli-exit-codes.md`), refused before
/// any run starts: nothing on stdout and no preparation/execution failure.
#[tokio::test]
async fn cli_zero_concurrency_is_a_usage_error_exit_2() {
    let h = AIPerfHarness::new().await;
    let argv = "profile --model m --url http://127.0.0.1:9 --concurrency 0";
    let r = h.run_no_server(argv);
    assert_eq!(r.exit_code, 2, "{argv}: {}", r.stderr);
    assert!(
        r.stderr
            .contains("--concurrency must contain positive values"),
        "{argv}: {}",
        r.stderr
    );
    assert!(r.stdout.is_empty(), "{argv}: {}", r.stdout);
    assert!(
        !r.stderr.contains("preparation_failed"),
        "{argv}: {}",
        r.stderr
    );
}

/// A Config-v2 zero concurrency is not decided from argv: the typed
/// phase-count check rejects it, a runtime-class failure (exit 1), before
/// execution. Open-stderr companion of
/// `semantic_error_with_spawn_closed_stderr_exits_1`.
#[tokio::test]
async fn config_v2_zero_concurrency_exits_1_before_execution() {
    let h = AIPerfHarness::new().await;
    let config_dir = tempfile::tempdir().expect("Config-v2 fixture directory");
    let config_path = config_dir.path().join("config.yaml");
    std::fs::write(
        &config_path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint: {url: http://127.0.0.1:9}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 0, requests: 1}\n",
    )
    .expect("write Config-v2 concurrency fixture");
    let argv = format!("profile --config {}", config_path.display());
    let r = h.run_no_server(&argv);
    assert_eq!(r.exit_code, 1, "{argv}: {}", r.stderr);
    assert!(r.stdout.is_empty(), "{argv}: {}", r.stdout);
    assert!(
        !r.stderr.contains("preparation_failed"),
        "{argv}: {}",
        r.stderr
    );
}

/// A dry-run-only value has no effect without its switch, even if invalid.
#[tokio::test]
async fn invalid_dry_run_clock_without_dry_run_is_ignored() {
    let h = AIPerfHarness::new().await;
    let result = h.run_no_server(concat!(
        "profile --model mock-model --tokenizer builtin ",
        "--url http://127.0.0.1:9 --dry-run-clock bogus --show-env"
    ));
    assert_eq!(result.exit_code, 0, "{}", result.stderr);
    assert!(
        !result.stderr.contains("--dry-run-clock must be"),
        "{}",
        result.stderr
    );
}

/// A Config-v2 file that cannot be inspected fails before any run starts:
/// exit 1 with the `aiperf: error:` dispatch prefix and the anyhow cause
/// chain, no traceback. Both sides exit 1 here; the pin locks the native
/// presentation.
#[tokio::test]
async fn missing_config_file_exits_1_clean() {
    let h = AIPerfHarness::new().await;
    let r = h.run_no_server(
        "profile --config /nonexistent/nope.yaml --model mock-model --url http://127.0.0.1:9",
    );
    assert_eq!(
        r.exit_code, 1,
        "a config inspect failure is a plain error, not a usage error; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("aiperf: error: inspect Config-v2 file /nonexistent/nope.yaml"),
        "stderr must carry the exact dispatch error line; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("caused by: No such file or directory (os error 2)"),
        "stderr must carry the anyhow cause chain; stderr:\n{}",
        r.stderr
    );
    assert!(
        !r.stderr.contains("Traceback"),
        "startup failures must not render a traceback; stderr:\n{}",
        r.stderr
    );
}

/// A tokenizer that cannot load fails the run
/// with exit 1 and a clean one-line `preparation_failed` naming the
/// tokenizer. The oracle prints a long multi-frame Python traceback for the same
/// input (exit 1); the native presentation is the kept behavior. Passing
/// `--tokenizer` explicitly suppresses the harness's default-tokenizer
/// injection (see `test_invalid_model_name_exits_with_error`).
#[tokio::test]
async fn tokenizer_load_failure_exits_1_without_traceback() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model mock-model \
         --tokenizer /nonexistent-tokenizer-path \
         --url {} \
         --request-count 1 \
         --concurrency 1",
        h.mock.url
    ));
    assert_eq!(
        r.exit_code, 1,
        "a tokenizer load failure must exit 1; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("preparation_failed"),
        "stderr must carry the preparation_failed class; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr.contains("/nonexistent-tokenizer-path"),
        "stderr must name the unresolvable tokenizer; stderr:\n{}",
        r.stderr
    );
    assert!(
        !r.stderr.contains("Traceback"),
        "the native crash classification is a clean one-liner, not a traceback; stderr:\n{}",
        r.stderr
    );
}

/// A corrupt gzip corpus passed with `--input-file` and no
/// `--custom-dataset-type` — the default invocation — fails the run with exit
/// 1 and a clean `preparation_failed` line that names the file and says the
/// gzip decoder is what failed. Before this, the line read only
/// `dataset I/O error`: the probe flattened the `DatasetError` through its
/// class-label `Display`, and the decoder rebuilt its error without the path.
/// The ambient decoded-byte ceiling is removed from the child so it can
/// neither refuse the corpus first nor stand in for the decode failure.
/// Dataset preparation runs after the oracle's logging handoff, so the ERROR
/// record and exit-errors panel are on stdout; stderr carries only the
/// pre-handoff echo.
#[tokio::test]
async fn corrupt_gzip_input_file_names_the_file_and_the_decoder() {
    let h = AIPerfHarness::new().await;
    let input = h.artifact_path().join("rows.jsonl.gz");
    // gzip magic and deflate method with reserved flag bits set: the magic
    // sniff selects the gzip decoder, which rejects the header.
    std::fs::write(&input, [0x1f_u8, 0x8b, 0x08, 0xe0, 0, 0, 0, 0, 0, 0xff])
        .expect("write corrupt gzip input");
    let r = h.run_env_without(
        &format!(
            "--model mock-model \
             --url {} \
             --input-file {} \
             --request-count 1 \
             --concurrency 1",
            h.mock.url,
            input.display()
        ),
        &[],
        &["AIPERF_DATASET_MAX_DECODED_BYTES"],
    );
    assert_eq!(
        r.exit_code,
        1,
        "a corrupt gzip input must exit 1; {}",
        r.output()
    );
    assert!(
        r.stdout.contains("preparation_failed"),
        "stdout must carry the preparation_failed class; {}",
        r.output()
    );
    assert!(
        r.stdout.contains("gzip dataset") && r.stdout.contains("could not be decoded"),
        "stdout must say the gzip decoder failed; {}",
        r.output()
    );
    assert!(
        r.stdout.contains("invalid gzip header"),
        "stdout must carry the decoder's own cause; {}",
        r.output()
    );
    assert!(
        r.stdout.contains("rows.jsonl.gz"),
        "stdout must name the corrupt file; {}",
        r.output()
    );
    assert!(
        !r.output().contains("Traceback"),
        "a corrupt input is a clean one-liner, not a traceback; {}",
        r.output()
    );
}

/// The native fires `--auto-plot` after a
/// successful run (the oracle's local single-run callback is dead code via
/// the controller's `os._exit` pre-emption). When the delegation cannot
/// start — pinned deterministically here with an empty `AIPERF_PYTHON`,
/// which `delegate::python_executable` rejects — the default policy
/// downgrades the failure to a warning and the run still exits 0 with its
/// artifacts intact.
#[tokio::test]
async fn auto_plot_delegation_failure_warns_and_preserves_exit_0() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model mock-model \
             --tokenizer builtin \
             --dry-run --dry-run-clock sim --dry-run-ttft-ms 20 --dry-run-itl-ms 5 \
             --url {} \
             --request-count 2 \
             --concurrency 1 \
             --ui none \
             --auto-plot",
            h.mock.url
        ),
        &[("AIPERF_PYTHON", "")],
    );
    assert_eq!(
        r.exit_code, 0,
        "a non-required auto-plot failure must not fail the run; stdout:\n{}",
        r.stdout
    );
    assert!(
        r.stdout
            .contains("auto-plot skipped: AIPERF_PYTHON must not be empty"),
        "stdout must carry the auto-plot downgrade warning; stdout:\n{}",
        r.stdout
    );
    assert!(
        h.artifact_path()
            .join("profile_export_aiperf.json")
            .exists(),
        "run artifacts must be intact after a downgraded auto-plot failure"
    );
}

/// The `--plot-required` arm of the same contract: the identical delegation
/// failure determines the profile exit status — exit 1 with the failure on
/// stdout and the run's artifacts still written (the plot is a post-run
/// step; the exports land before it runs).
#[tokio::test]
async fn auto_plot_required_failure_exits_1() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model mock-model \
             --tokenizer builtin \
             --dry-run --dry-run-clock sim --dry-run-ttft-ms 20 --dry-run-itl-ms 5 \
             --url {} \
             --request-count 2 \
             --concurrency 1 \
             --ui none \
             --auto-plot \
             --plot-required",
            h.mock.url
        ),
        &[("AIPERF_PYTHON", "")],
    );
    assert_eq!(
        r.exit_code, 1,
        "a required auto-plot failure must fail the run; stdout:\n{}",
        r.stdout
    );
    assert!(
        r.stdout
            .contains("auto-plot skipped: AIPERF_PYTHON must not be empty"),
        "stdout must carry the auto-plot failure; stdout:\n{}",
        r.stdout
    );
    assert!(
        h.artifact_path()
            .join("profile_export_aiperf.json")
            .exists(),
        "run artifacts must be intact even when the required plot fails"
    );
}

/// A Config-v2 zero concurrency is refused by the typed phase-count
/// check with exit 1, unlike the argv-only concurrency guard (exit 2). This is
/// not a general value-content classification. It must keep its own exit code
/// when stderr is closed from spawn. The top-level error report rides the
/// quiet emitter, so the closed pipe cannot panic `main` into 101 (a raw `eprintln!`
/// at the profile Err arm would panic on EPIPE).
/// With the report's destination gone, the exit code is the classification.
#[cfg(unix)]
#[tokio::test]
async fn semantic_error_with_spawn_closed_stderr_exits_1() {
    use std::io::Read;
    use std::process::{Command, Stdio};

    let bin = exec_binary();
    let config_dir = tempfile::tempdir().expect("Config-v2 fixture directory");
    let config_path = config_dir.path().join("config.yaml");
    std::fs::write(
        &config_path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint: {url: http://127.0.0.1:9}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 0, requests: 1}\n",
    )
    .expect("write Config-v2 concurrency fixture");
    let config_arg = config_path.to_string_lossy().into_owned();
    let mut cmd = Command::new(&bin);
    cmd.arg("profile")
        .args(["--config", &config_arg])
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped());
    let (read_end, write_end) = std::io::pipe().expect("pipe");
    drop(read_end);
    cmd.stderr(Stdio::from(write_end));
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));
    let mut stdout_pipe = child.stdout.take().expect("child stdout");
    // Bounded wait: poll instead of blocking on the pipe read, so a
    // pathological child cannot hang the test (kill at the deadline).
    let hard_deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let status = loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None if std::time::Instant::now() >= hard_deadline => {
                let _ = child.kill();
                break child.wait().expect("wait after kill");
            }
            None => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    };
    let mut stdout_text = String::new();
    stdout_pipe
        .read_to_string(&mut stdout_text)
        .expect("read stdout");
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 1,
        "a value-content refusal keeps its semantic exit code under a \
         closed stderr; 101 would mean the top-level error report panicked \
         on EPIPE\nstdout:\n{stdout_text}"
    );
    assert!(
        !stdout_text.contains("concurrency"),
        "the refusal text belongs to stderr, which is closed — nothing may \
         move to stdout\nstdout:\n{stdout_text}"
    );
}

/// Bounded wait shared by the closed-stderr classification pins: poll
/// `try_wait` with a deadline (kill at the deadline) instead of blocking on
/// a read or an unbounded wait.
#[cfg(unix)]
async fn wait_bounded(child: &mut std::process::Child) -> std::process::ExitStatus {
    let hard_deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    loop {
        match child.try_wait().expect("try_wait") {
            Some(status) => break status,
            None if std::time::Instant::now() >= hard_deadline => {
                let _ = child.kill();
                break child.wait().expect("wait after kill");
            }
            None => tokio::time::sleep(std::time::Duration::from_millis(50)).await,
        }
    }
}

/// Collect the captured stdout of a closed-stderr spawn.
#[cfg(unix)]
fn collect_stdout(
    out_thread: std::thread::JoinHandle<()>,
    out_buf: std::sync::Arc<std::sync::Mutex<String>>,
) -> String {
    out_thread.join().ok();
    std::sync::Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default()
}

/// The private sweep validator's rejection report rides the quiet
/// emitter — under a spawn-closed stderr the rejection exits 2 AND its
/// machine-readable payload is still written to stdout (a raw
/// `eprintln!` would panic before the payload write: exit 101, payload lost).
#[cfg(unix)]
#[tokio::test]
async fn kube_sweep_rejection_survives_closed_stderr_with_payload() {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    let bin = exec_binary();
    let mut cmd = Command::new(&bin);
    cmd.arg("--kube-validate-sweep")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    let (read_end, write_end) = std::io::pipe().expect("pipe");
    drop(read_end);
    cmd.stderr(Stdio::from(write_end));
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));
    child
        .stdin
        .take()
        .expect("child stdin")
        .write_all(br#"{"not":"a sweep"}"#)
        .expect("write request");
    let status = wait_bounded(&mut child).await;
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 2,
        "the rejection's usage classification must survive a spawn-closed \
         stderr (101 would mean the rejection report panicked on EPIPE)"
    );
    let mut stdout_text = String::new();
    std::io::Read::read_to_string(
        &mut child.stdout.take().expect("child stdout"),
        &mut stdout_text,
    )
    .expect("read stdout");
    let payload: serde_json::Value = serde_json::from_str(stdout_text.trim()).unwrap_or_else(|e| {
        panic!("the rejection payload must be written as JSON: {e}\nstdout:\n{stdout_text}")
    });
    assert!(
        payload.is_object() && !payload.as_object().unwrap().is_empty(),
        "the rejection payload must survive: {payload}"
    );
}

/// Usage-class command-internal refusals keep exit 2 under a
/// spawn-closed stderr (`metrics` unknown subcommand).
#[cfg(unix)]
#[tokio::test]
async fn metrics_unknown_subcommand_exits_2_with_closed_stderr() {
    let args = shell_split("metrics bogus");
    let (mut child, out_buf, out_thread) = spawn_with_closed_stderr(&args);
    let status = wait_bounded(&mut child).await;
    let stdout_text = collect_stdout(out_thread, out_buf);
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 2,
        "the usage classification must survive a spawn-closed stderr\nstdout:\n{stdout_text}"
    );
}

/// Usage-class command-internal refusals keep exit 2 under a
/// spawn-closed stderr (`kube` unknown command).
#[cfg(unix)]
#[tokio::test]
async fn kube_unknown_command_exits_2_with_closed_stderr() {
    let args = shell_split("kube bogus");
    let (mut child, out_buf, out_thread) = spawn_with_closed_stderr(&args);
    let status = wait_bounded(&mut child).await;
    let stdout_text = collect_stdout(out_thread, out_buf);
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 2,
        "the usage classification must survive a spawn-closed stderr\nstdout:\n{stdout_text}"
    );
}

/// `config validate`'s invalid-config report keeps exit 1 under a
/// spawn-closed stderr.
#[cfg(unix)]
#[tokio::test]
async fn config_validate_invalid_exits_1_with_closed_stderr() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("invalid.yaml");
    std::fs::write(&path, "{ not valid yaml").expect("write invalid config");
    let args = vec![
        "config".to_string(),
        "validate".to_string(),
        path.display().to_string(),
    ];
    let (mut child, out_buf, out_thread) = spawn_with_closed_stderr(&args);
    let status = wait_bounded(&mut child).await;
    let stdout_text = collect_stdout(out_thread, out_buf);
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 1,
        "the invalid classification must survive a spawn-closed stderr\nstdout:\n{stdout_text}"
    );
}

/// `eval compare --tolerance 0`'s usage refusal keeps exit 2
/// under a spawn-closed stderr.
#[cfg(unix)]
#[tokio::test]
async fn eval_compare_tolerance_exits_2_with_closed_stderr() {
    // DIR_A is required positionally — without it clap rejects first and the
    // tolerance arm is never reached (the vacuous shape the final caught).
    let dir = tempfile::tempdir().expect("tempdir");
    let args = vec![
        "eval".to_string(),
        "compare".to_string(),
        "--tolerance".to_string(),
        "0".to_string(),
        dir.path().join("a").display().to_string(),
    ];
    let (mut child, out_buf, out_thread) = spawn_with_closed_stderr(&args);
    let status = wait_bounded(&mut child).await;
    let stdout_text = collect_stdout(out_thread, out_buf);
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 2,
        "the usage classification must survive a spawn-closed stderr\nstdout:\n{stdout_text}"
    );
    // Open-stderr companion: the same recipe with a live stderr must print
    // the arm's own message — the wrong-arm class these pins guard against.
    let h = AIPerfHarness::new().await;
    let r = h.run_no_server(&format!(
        "eval compare --tolerance 0 {}",
        dir.path().join("a").display()
    ));
    assert_eq!(r.exit_code, 2);
    assert!(
        r.stderr
            .contains("usage: --tolerance must be a positive finite pass-rate value"),
        "the tolerance arm names itself on an open stderr:\n{}",
        r.stderr
    );
}

/// A VALID config whose SLO warnings print to stderr keeps exit
/// 0 under a spawn-closed stderr — the runtime-proven success-collapse
/// case (warnings are best-effort, never classification-bearing).
#[cfg(unix)]
#[tokio::test]
async fn config_validate_slo_warnings_exit_0_with_closed_stderr() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("valid.yaml");
    std::fs::write(
        &path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint:\n    url: \"http://127.0.0.1:9/v1/chat/completions\"\n    type: chat\n    streaming: false\n  dataset:\n    prompts:\n      isl: 10\n      osl: 10\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\n  slos:\n    time_to_first_token: 100\n",
    )
    .expect("write valid config");
    let args = vec![
        "config".to_string(),
        "validate".to_string(),
        path.display().to_string(),
    ];
    let (mut child, out_buf, out_thread) = spawn_with_closed_stderr(&args);
    let status = wait_bounded(&mut child).await;
    let stdout_text = collect_stdout(out_thread, out_buf);
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 0,
        "a valid config with SLO warnings must keep exit 0 under a \
         spawn-closed stderr (101 would mean a warning print panicked)\nstdout:\n{stdout_text}"
    );
}

/// `cache create` with a sweep config keeps exit 1 under a
/// spawn-closed stderr (representative of the cache.rs refusal family).
#[cfg(unix)]
#[tokio::test]
async fn cache_create_sweep_config_exits_1_with_closed_stderr() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("sweep.yaml");
    std::fs::write(
        &path,
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: gpt-4\n  endpoint:\n    url: \"http://127.0.0.1:9/v1/chat/completions\"\n    type: chat\n  dataset:\n    prompts:\n      isl: 10\n      osl: 10\n  profiling:\n    type: concurrency\n    requests: 1\n    concurrency: 1\nsweep:\n  type: grid\n  parameters:\n    profiling.concurrency: [1, 2]\n",
    )
    .expect("write sweep config");
    let args = vec![
        "cache".to_string(),
        "create".to_string(),
        "-f".to_string(),
        path.display().to_string(),
        "-o".to_string(),
        dir.path().join("out.tar.zst").display().to_string(),
    ];
    let (mut child, out_buf, out_thread) = spawn_with_closed_stderr(&args);
    let status = wait_bounded(&mut child).await;
    let stdout_text = collect_stdout(out_thread, out_buf);
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 1,
        "the sweep-refusal classification must survive a spawn-closed stderr\nstdout:\n{stdout_text}"
    );
    // Open-stderr companion: the same recipe must reach the sweep refusal
    // and print its own message (the wrong-arm class these pins guard).
    let h = AIPerfHarness::new().await;
    let r = h.run_no_server(&format!(
        "cache create -f {} -o {}",
        path.display(),
        dir.path().join("out-open.tar.zst").display()
    ));
    assert_eq!(r.exit_code, 1);
    assert!(
        r.stderr.contains(
            "cache create requires exactly one resolved run; the supplied config declares a sweep"
        ),
        "the sweep refusal names itself on an open stderr:\n{}",
        r.stderr
    );
}

/// The native top-level error boundary preserves bracketed message text
/// verbatim.
///
/// The oracle escapes exception text before substituting it into a Rich
/// markup template (`cli_utils.py:126` at the pinned oracle)
/// because a raw `Panel` parses `[accuracy]` as a style tag and silently
/// drops it — the defect that corrupted the missing-lighteval hint from
/// `aiperf[accuracy]` to `aiperf`. The native boundary emits plain text, so
/// the same text must survive the whole binary unchanged. `synthesize`'s
/// `restart_turn_range[0]` refusal is a real CLI-reachable bracketed message,
/// so this exercises the process boundary rather than the formatter alone.
#[tokio::test]
async fn bracketed_error_message_survives_verbatim() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().expect("tempdir");
    let config = dir.path().join("bad-session-config.json");
    std::fs::write(&config, r#"{"restart_turn_range": ["not-an-integer", 5]}"#)
        .expect("write session config");
    let r = h.run_no_server(&format!(
        "synthesize agentic-code --num-sessions 1 --config {} --output {}",
        config.display(),
        dir.path().display()
    ));
    assert_eq!(
        r.exit_code, 1,
        "a config-load failure is a runtime error, not a usage error; stderr:\n{}",
        r.stderr
    );
    assert!(
        r.stderr
            .contains("restart_turn_range[0] must be an integer"),
        "the bracketed index must survive verbatim; stderr:\n{}",
        r.stderr
    );
    assert!(
        !r.stderr.contains("Traceback"),
        "the native boundary never renders a traceback; stderr:\n{}",
        r.stderr
    );
    for corner in ['\u{256d}', '\u{2570}'] {
        assert!(
            !r.stderr.contains(corner),
            "the native boundary renders bounded text, not a Rich panel ({corner:?}); stderr:\n{}",
            r.stderr
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn local_telemetry_exhaustion_publishes_partial_ready() {
    let h = AIPerfHarness::new().await;
    let (metrics_url, metrics_hits, metrics_task) = large_metrics_server().await;
    let r = h.run_env(
        &format!(
            "--model mock --url {} --server-metrics {} --request-count 2 --concurrency 1 --request-rate 1 --isl 4 --osl 2",
            h.mock.url, metrics_url
        ),
        &[
            ("AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES", "1048576"),
            ("AIPERF_SERVER_METRICS_STORAGE_FLUSH_BYTES", "4096"),
            ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "0.001"),
        ],
    );
    metrics_task.abort();
    let _ = metrics_task.await;
    assert!(
        metrics_hits.load(std::sync::atomic::Ordering::SeqCst) >= 2,
        "the exhaustion test must drive the small-then-large scrape sequence"
    );
    assert_eq!(
        r.exit_code, 1,
        "telemetry exhaustion fails the run honestly"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(r.artifacts.dir.join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert_eq!(
        marker["failed_exporters"][0],
        "server_metrics_collection_stopped"
    );
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), 2, "both canonical inference rows survive");
    let identities: std::collections::BTreeSet<_> = records
        .iter()
        .map(|record| record["metadata"]["x_request_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        identities.len(),
        2,
        "the surviving rows are distinct requests"
    );
    let summary = r.artifacts.json();
    assert!(
        summary["server_metrics_error_summary"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| {
                error["error_details"]["type"] == "server_metrics_collection_stopped"
                    && error["error_details"]["message"]
                        .as_str()
                        .is_some_and(|message| message.contains("1048576"))
            }),
        "the local summary exposes the byte-budget diagnostic: {summary}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn telemetry_exhaustion_preserves_inference_artifacts_with_degraded_status() {
    let h = AIPerfHarness::new().await;
    let (metrics_url, metrics_hits, metrics_task) = large_metrics_server().await;
    let r = h.run_env(
        &format!(
            "--model mock --url {} --server-metrics {} --request-count 2 --concurrency 1 --request-rate 1 --isl 4 --osl 2 --worker-groups 2",
            h.mock.url, metrics_url
        ),
        &[
            ("AIPERF_SERVER_METRICS_STORAGE_MAX_BYTES", "1048576"),
            ("AIPERF_SERVER_METRICS_STORAGE_FLUSH_BYTES", "4096"),
            ("AIPERF_SERVER_METRICS_COLLECTION_INTERVAL", "0.001"),
            ("AIPERF_TEST_RECORD_CHECKPOINT", "1"),
        ],
    );
    metrics_task.abort();
    let _ = metrics_task.await;
    assert!(
        metrics_hits.load(std::sync::atomic::Ordering::SeqCst) >= 2,
        "the exhaustion test must drive the small-then-large scrape sequence"
    );

    assert_eq!(
        r.exit_code, 1,
        "telemetry exhaustion fails the run honestly: {}",
        r.stderr
    );
    let records = r.artifacts.jsonl();
    assert_eq!(
        records.len(),
        2,
        "both canonical inference records remain available after telemetry exhaustion: {}",
        r.stderr
    );
    let identities: std::collections::BTreeSet<_> = records
        .iter()
        .map(|record| record["metadata"]["x_request_id"].as_str().unwrap())
        .collect();
    assert_eq!(
        identities.len(),
        2,
        "the surviving rows are distinct requests"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(r.artifacts.dir.join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["partial"], true);
    assert_eq!(marker["was_cancelled"], false);
    assert_eq!(
        marker["failed_exporters"][0],
        "server_metrics_collection_stopped"
    );

    assert!(
        !r.artifacts
            .dir
            .join("checkpoints/profile_export.jsonl")
            .exists(),
        "partial readiness retires the live checkpoint alias"
    );

    let summary = r.artifacts.json();
    assert!(
        summary["server_metrics_error_summary"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| {
                error["error_details"]["type"] == "server_metrics_collection_stopped"
                    && error["error_details"]["message"]
                        .as_str()
                        .is_some_and(|message| message.contains("1048576"))
            }),
        "the degraded telemetry byte-budget failure remains visible in the summary: {summary}"
    );
}

#[tokio::test]
async fn healthy_native_checkpoint_retires_only_after_complete_readiness() {
    use tokio::io::AsyncReadExt;

    let h = AIPerfHarness::new().await;
    let checkpoint = h.artifact_path().join("checkpoints/profile_export.jsonl");
    let mut command = tokio::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .arg("profile")
        .args(["--model", "mock", "--url"])
        .arg(&h.mock.url)
        .args([
            "--request-count",
            "2",
            "--concurrency",
            "1",
            "--isl",
            "4",
            "--osl",
            "2",
            "--worker-groups",
            "2",
            "--artifact-dir",
        ])
        .arg(h.artifact_path())
        .arg("--tokenizer")
        .arg(default_tokenizer())
        .env("AIPERF_TEST_RECORD_CHECKPOINT", "1")
        .env("AIPERF_RECORD_CHECKPOINT_INTERVAL", "0.05")
        .env("AIPERF_TEST_DISTRIBUTED_POST_COMMIT_PAUSE_MS", "1000")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().unwrap();
    let mut stderr_pipe = child.stderr.take().unwrap();
    let stderr_task = tokio::spawn(async move {
        let mut stderr = String::new();
        stderr_pipe.read_to_string(&mut stderr).await.unwrap();
        stderr
    });
    let parse_rows = |bytes: &[u8]| {
        let text = std::str::from_utf8(bytes).ok()?;
        let mut rows = std::collections::BTreeMap::new();
        for line in text.lines() {
            let value: serde_json::Value = serde_json::from_str(line).ok()?;
            rows.insert(
                value["metadata"]["x_request_id"].as_str()?.to_owned(),
                value,
            );
        }
        Some(rows)
    };

    // Start the results sidecar before the one-second post-commit window. Its
    // checkpoint route is available before readiness; no extended pause override
    // or sidecar startup race is needed.
    let mut sidecar = None;
    let mut sidecar_port = 0;
    for _ in 0..3 {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let mut candidate = tokio::process::Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("--kube-results-sidecar")
        .env("AIPERF_RESULTS_DIR", h.artifact_path())
        .env("AIPERF_RESULTS_SIDECAR_PORT", port.to_string())
        .env("AIPERF_LOG", "error")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .unwrap();
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        let listening = loop {
            if tokio::net::TcpStream::connect(("127.0.0.1", port))
                .await
                .is_ok()
            {
                break true;
            }
            if candidate.try_wait().unwrap().is_some() || tokio::time::Instant::now() >= deadline {
                break false;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        };
        if listening {
            sidecar = Some(candidate);
            sidecar_port = port;
            break;
        }
        let _ = candidate.kill().await;
        let _ = candidate.wait().await;
    }
    let mut sidecar = sidecar.expect("results sidecar failed three bounded bind attempts");
    let port = sidecar_port;

    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(60);
    let retained = loop {
        assert!(
            child.try_wait().unwrap().is_none(),
            "profile exited before both live checkpoint rows were observed"
        );
        if let Ok(bytes) = std::fs::read(&checkpoint)
            && parse_rows(&bytes).is_some_and(|rows| rows.len() == 2)
        {
            break bytes;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "two complete live checkpoint rows were never observed"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    };
    let live_rows = parse_rows(&retained).unwrap();
    assert_eq!(live_rows.len(), 2);
    assert!(
        !h.artifact_path()
            .join(".aiperf_results_ready.json")
            .exists()
    );

    let response = match tokio::time::timeout(
        std::time::Duration::from_secs(5),
        reqwest::Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!(
                "http://127.0.0.1:{port}/api/results/files/checkpoints/profile_export.jsonl"
            ))
            .header(reqwest::header::ACCEPT_ENCODING, "identity")
            .send(),
    )
    .await
    {
        Ok(Ok(response)) => response,
        outcome => {
            let _ = sidecar.kill().await;
            let _ = sidecar.wait().await;
            let _ = child.kill().await;
            let _ = child.wait().await;
            let stderr = stderr_task.await.unwrap();
            panic!("checkpoint request failed: {outcome:?}; stderr: {stderr}");
        }
    };
    assert!(
        response.status().is_success(),
        "pre-ready checkpoint fetch failed: {response:?}"
    );
    let body = match tokio::time::timeout(std::time::Duration::from_secs(5), response.bytes()).await
    {
        Ok(Ok(body)) => body,
        outcome => {
            let _ = sidecar.kill().await;
            let _ = sidecar.wait().await;
            let _ = child.kill().await;
            let _ = child.wait().await;
            let stderr = stderr_task.await.unwrap();
            panic!("checkpoint body failed: {outcome:?}; stderr: {stderr}");
        }
    };
    assert_eq!(body.as_ref(), retained.as_slice());
    sidecar.kill().await.unwrap();
    let _ = sidecar.wait().await;

    let status = match tokio::time::timeout(std::time::Duration::from_secs(15), child.wait()).await
    {
        Ok(Ok(status)) => status,
        outcome => {
            let _ = child.kill().await;
            let _ = child.wait().await;
            let stderr = stderr_task.await.unwrap();
            panic!("checkpoint profile did not exit: {outcome:?}; stderr: {stderr}");
        }
    };
    let stderr = stderr_task.await.unwrap();
    assert!(status.success(), "healthy checkpoint run failed: {stderr}");
    assert!(!checkpoint.exists());
    let final_bytes = std::fs::read(h.artifact_path().join("profile_export.jsonl")).unwrap();
    let final_rows = parse_rows(&final_bytes).expect("canonical rows remain valid JSONL");
    assert_eq!(final_rows.len(), 2);
    assert_eq!(
        live_rows, final_rows,
        "live and canonical records match by x_request_id and full payload"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(h.artifact_path().join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["partial"], false);
}

#[tokio::test]
async fn distributed_marker_collision_classifies_and_retains_live_checkpoint() {
    let h = AIPerfHarness::new().await;
    let marker_path = h.artifact_path().join(".aiperf_results_ready.json");
    std::fs::write(&marker_path, b"independent marker\n").unwrap();
    let r = h.run_env(
        &format!(
            "--model mock --url {} --request-count 2 --concurrency 1 --isl 4 --osl 2 --worker-groups 2",
            h.mock.url
        ),
        &[("AIPERF_TEST_RECORD_CHECKPOINT", "1")],
    );
    assert_eq!(r.exit_code, 1);
    assert!(
        r.output().contains("results_ready_marker_failed"),
        "{}",
        r.output()
    );
    assert_eq!(std::fs::read(marker_path).unwrap(), b"independent marker\n");
    let checkpoint = r.artifacts.dir.join("checkpoints/profile_export.jsonl");
    let retained = std::fs::read_to_string(checkpoint).unwrap();
    assert_eq!(retained.lines().count(), 2);
    for line in retained.lines() {
        let _: serde_json::Value = serde_json::from_str(line).unwrap();
    }
}

#[tokio::test]
async fn local_marker_collision_returns_marker_failure_without_replacing_it() {
    let h = AIPerfHarness::new().await;
    let marker_path = h.artifact_path().join(".aiperf_results_ready.json");
    std::fs::write(&marker_path, b"local independent marker\n").unwrap();
    let r = h.run_env(
        &format!(
            "--model mock --url {} --request-count 1 --concurrency 1 --isl 4 --osl 2",
            h.mock.url
        ),
        &[],
    );
    assert_eq!(r.exit_code, 1);
    assert!(
        r.output().contains("results_ready_marker_failed"),
        "{}",
        r.output()
    );
    assert_eq!(
        std::fs::read(marker_path).unwrap(),
        b"local independent marker\n"
    );
}

#[tokio::test]
async fn degraded_checkpoint_preserves_canonical_export_and_complete_readiness() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model mock --url {} --request-count 2 --concurrency 1 --isl 4 --osl 2 --worker-groups 2",
            h.mock.url
        ),
        &[
            ("AIPERF_TEST_RECORD_CHECKPOINT", "1"),
            ("AIPERF_TEST_FAIL_REQUEST_CHECKPOINT", "1"),
        ],
    );
    assert_eq!(
        r.exit_code, 0,
        "checkpoint-only failure changed the run outcome: {}",
        r.stderr
    );
    assert_eq!(r.artifacts.jsonl().len(), 2, "canonical final rows survive");
    let summary = r.artifacts.json();
    assert!(
        summary["error_summary"]
            .as_array()
            .unwrap()
            .iter()
            .any(|error| error["error_details"]["type"] == "request_checkpoint_incomplete"),
        "checkpoint degradation is visible in final error_summary: {summary}"
    );
    let marker: serde_json::Value = serde_json::from_slice(
        &std::fs::read(r.artifacts.dir.join(".aiperf_results_ready.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(marker["partial"], false);
    assert!(
        !r.artifacts
            .dir
            .join("checkpoints/profile_export.jsonl")
            .exists()
    );
}

#[tokio::test]
async fn failed_artifact_done_is_not_telemetry_and_retains_checkpoint() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env(
        &format!(
            "--model mock --url {} --request-count 2 --concurrency 1 --isl 4 --osl 2 --worker-groups 2",
            h.mock.url
        ),
        &[
            ("AIPERF_TEST_RECORD_CHECKPOINT", "1"),
            ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
            ("AIPERF_TEST_FAIL_ARTIFACT_DONE", "1"),
        ],
    );
    assert_ne!(r.exit_code, 0);
    assert!(
        r.output().contains("done marker returned HTTP 500"),
        "the observed failure must be the injected /done response: {}",
        r.output()
    );
    assert!(
        !r.output().contains("server_metrics_collection_stopped"),
        "artifact upload failure must stay distinct from telemetry: {}",
        r.output()
    );
    assert!(
        r.artifacts
            .dir
            .join("checkpoints/profile_export.jsonl")
            .exists()
    );
    assert!(!r.artifacts.dir.join(".aiperf_results_ready.json").exists());
}
