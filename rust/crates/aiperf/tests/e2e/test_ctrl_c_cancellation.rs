// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ctrl+C stops admission, drains in-flight requests, and writes cancelled results.

#[path = "test_profile_tty.rs"]
mod test_profile_tty;

use crate::common;
use common::*;

use std::io::Read;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The engine child's first oracle log line after it emits `run_started`
/// (`Initialized N phase(s): [...]`): the run is executing.
const RUN_STARTED: &str = "phase(s): [";

fn capture_shutdown_pipe(mut pipe: impl Read, display: Arc<Mutex<String>>) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 4096];
    loop {
        let size = pipe
            .read(&mut chunk)
            .expect("read original shutdown child pipe");
        if size == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..size]);
        let text = String::from_utf8_lossy(&chunk[..size]);
        display.lock().unwrap().push_str(&text);
    }
    bytes
}

#[test]
fn shutdown_pipe_retains_original_non_utf8_bytes_and_display() {
    let display = Arc::new(Mutex::new(String::new()));
    let original = b"phase(s): [\0\xff\npartial\xfe";
    let bytes = capture_shutdown_pipe(std::io::Cursor::new(original), display.clone());
    assert_eq!(bytes, original);
    assert_eq!(*display.lock().unwrap(), String::from_utf8_lossy(original));
    assert_eq!(display.lock().unwrap().matches(RUN_STARTED).count(), 1);
}

#[test]
fn shutdown_pipe_read_failure_cannot_become_successful_empty_capture() {
    struct FailedReader;
    impl Read for FailedReader {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("fixture read failure"))
        }
    }
    let display = Arc::new(Mutex::new(String::new()));
    assert!(std::panic::catch_unwind(|| capture_shutdown_pipe(FailedReader, display)).is_err());
}

#[test]
fn shutdown_budget_failure_observes_original_result_before_strict_panic() {
    // Exact virtual companions to the live signal-to-process-exit budgets below.
    // Adjacent nanoseconds pin the strict boundary without host scheduling noise.
    for elapsed_ns in [2_999_999_999, 3_000_000_000, 3_000_000_001] {
        let clock = aiperf_core::clock::SimClock::new_at(17);
        let signal_at = clock.now_ns();
        clock.advance_to(signal_at + elapsed_ns);
        let elapsed = Duration::from_nanos((clock.now_ns() - signal_at) as u64);
        let artifacts = tempfile::tempdir().unwrap();
        let result = RunResult {
            exit_code: 130,
            stdout: "stdout".into(),
            stderr: "stderr".into(),
            stdout_bytes: Some(b"stdout\0\xff".to_vec()),
            stderr_bytes: Some(b"stderr\xfe".to_vec()),
            artifacts: ArtifactReader {
                dir: artifacts.path().to_owned(),
            },
        };
        let observed = std::cell::RefCell::new(Vec::new());
        let observation = serde_json::json!({"budget_elapsed_ns": elapsed_ns.to_string()});
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            finish_shutdown(
                result,
                Duration::from_secs(3),
                elapsed,
                observation.clone(),
                |result, actual, is_budget_exceeded| {
                    observed.borrow_mut().push((
                        result.exit_code,
                        result.stdout_bytes.clone(),
                        result.stderr_bytes.clone(),
                        result.artifacts.dir.clone(),
                        actual,
                        is_budget_exceeded,
                    ));
                },
            )
        }));
        assert_eq!(outcome.is_err(), elapsed_ns >= 3_000_000_000);
        if let Err(panic) = outcome {
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied())
                .unwrap();
            assert!(
                message.starts_with("cancellation exceeded 3s:"),
                "{message}"
            );
        }
        let mut observed = observed.into_inner();
        assert_eq!(observed.len(), 1);
        let (exit_code, stdout, stderr, directory, actual, is_budget_exceeded) =
            observed.pop().unwrap();
        assert_eq!(is_budget_exceeded, elapsed_ns >= 3_000_000_000);
        assert_eq!(exit_code, 130);
        assert_eq!(stdout.as_deref(), Some(b"stdout\0\xff".as_slice()));
        assert_eq!(stderr.as_deref(), Some(b"stderr\xfe".as_slice()));
        assert_eq!(actual, observation);
        assert_eq!(directory, artifacts.path());
    }
}

/// Virtual companion to public SIGINT coverage: the exact cancellation instant
/// reaches every active group, and a late/duplicate terminal cannot double-settle.
/// OS delivery and closed-pipe/export survival remain live controls below.
#[test]
fn simclock_cancel_frames_stamp_every_group_and_settle_each_credit_once() {
    use aiperf_engine::distributed::credit::protocol::{
        ControllerCreditCommand, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
        worker_group_worker_id,
    };
    use aiperf_engine::distributed::credit::router::CreditEventOutcome;
    use aiperf_workloads::routing::events::{
        CompletionEvidence, CreditReturnEvent, CreditReturnKind,
    };
    use aiperf_workloads::routing::ids::Tick;

    let (clock, mut router, commands) =
        super::test_distributed_centralized_routing::virtual_credit_topology();
    let signal_at = 500_000_001;
    clock.advance_to(signal_at);
    let cancelled = router.cancel_all().unwrap();
    assert_eq!(cancelled.len(), 2);
    for (cancel, issued) in cancelled.iter().zip(&commands) {
        assert_eq!(cancel.worker_group_id, issued.worker_group_id);
        let ControllerCreditCommand::Credit(dispatch) = &issued.command else {
            unreachable!()
        };
        assert_eq!(
            cancel.command,
            ControllerCreditCommand::Cancel {
                credits: vec![dispatch.credit],
                at: Tick(signal_at as u64),
            }
        );
    }
    // A return can race the forwarded cancellation; both legitimate outcomes
    // settle once, independent of how long the observer took to see them.
    for (index, issued) in commands.iter().enumerate() {
        clock.advance_to(signal_at + 200_000_000 + index as i64);
        let ControllerCreditCommand::Credit(dispatch) = &issued.command else {
            unreachable!()
        };
        let kind = if index == 0 {
            CreditReturnKind::Normal
        } else {
            CreditReturnKind::Cancelled
        };
        let frame = WorkerGroupCreditFrame::new(
            issued.worker_group_id,
            1,
            WorkerGroupCreditEvent::Return(CreditReturnEvent {
                worker: worker_group_worker_id(issued.worker_group_id),
                credit: dispatch.credit,
                kind,
                at: Tick(clock.now_ns() as u64),
                context_overflow: false,
                completion_error: CompletionEvidence::Unreported,
                end_conversation_on_truncation: false,
            }),
        );
        assert_eq!(
            router.apply_event(&frame).unwrap(),
            CreditEventOutcome::Settled { kind }
        );
        assert_eq!(
            router.apply_event(&frame).unwrap(),
            CreditEventOutcome::AlreadySettled
        );
        assert_eq!(router.active_credits(issued.worker_group_id).unwrap(), 0);
        assert!(router.cancel_credit(dispatch.credit).unwrap().is_none());
    }
    assert!(router.cancel_all().unwrap().is_empty());
}

/// Spawn `aiperf profile <args> --artifact-dir <dir> --tokenizer <model>`, wait for the
/// requested native-run start and optionally new completed mock requests, delay
/// `sigint_delay`, send SIGINT, and wait for partial artifacts. The public
/// parent forwards the signal and sends a typed cancellation control to its child.
/// With `whole_process_group`, SIGINT reaches the parent's foreground group,
/// as a terminal Ctrl-C does; the isolated execution child receives forwarding.
///
/// Returns a `RunResult` reading the emitted artifact tree.
// Only the unix signal tests call this; the ungated graceful-cancel path uses
// the budget/gate helpers below (same pattern as the Shutdown enum's allow).
#[cfg_attr(not(unix), allow(dead_code))]
fn run_with_sigint(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
) -> RunResult {
    run_with_shutdown(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        Shutdown::Interrupt,
    )
}

// Parent exit timing includes debug teardown and observer scheduling, not just
// cancellation: a prior run logged ~0.38s phase cancel/drain plus ~0.15s exports,
// yet the parent's 3s bound failed (without an exit/join timing breakdown).
// Budget observed child exit at 10s debug / 3s release, excluding reader joins.
// The e2e suite runs a debug build today: only the 10s bound is enforced there;
// the release 3s bound is not exercised.
// Both are below the graceful fixture's 20s workload, catching ignored SIGINT;
// cancelled artifacts and warmup-only rows independently pin routing, and the
// no-results guard's exit 1 (not the forwarded signal's 130) pins the
// warmup-cancel reporting outcome.
fn run_with_sigint_exit_budget(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
) -> RunResult {
    let budget = Duration::from_secs(if cfg!(debug_assertions) { 10 } else { 3 });
    run_with_shutdown_gate(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        Shutdown::Interrupt,
        false,
        Some(budget),
        &[],
    )
}

// Terminate and DoubleInterrupt are constructed only by the unix signal
// tests; the Windows graceful-cancel path uses Interrupt alone.
#[cfg_attr(not(unix), allow(dead_code))]
#[derive(Clone, Copy)]
pub(crate) enum Shutdown {
    Interrupt,
    Terminate,
    DoubleInterrupt,
}

#[cfg_attr(not(unix), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn run_with_shutdown(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
    shutdown: Shutdown,
) -> RunResult {
    run_with_shutdown_gate(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        shutdown,
        false,
        None,
        &[],
    )
}

/// Transition probes count completions from before spawn, not after a log poll
/// that could miss the last warmup response. This narrows the public signal
/// window; it does not establish which worker entered fixed readiness first.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_shutdown_gate(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
    shutdown: Shutdown,
    transition_probe: bool,
    child_exit_budget: Option<Duration>,
    extra_env: &[(&str, &str)],
) -> RunResult {
    run_with_shutdown_gate_when(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        shutdown,
        transition_probe,
        child_exit_budget,
        extra_env,
        || true,
    )
}

/// Wait for a caller-owned causal observation before sending the shutdown signal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_shutdown_gate_when(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
    shutdown: Shutdown,
    transition_probe: bool,
    child_exit_budget: Option<Duration>,
    extra_env: &[(&str, &str)],
    shutdown_ready: impl Fn() -> bool,
) -> RunResult {
    run_with_shutdown_gate_when_observed(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        shutdown,
        transition_probe,
        child_exit_budget,
        extra_env,
        shutdown_ready,
        |_, _, _| {},
    )
}

/// Wait for a caller-owned causal observation before sending the shutdown signal.
// Only the unix signal tests call this; its one caller,
// `test_image_retrieval_endpoint::ctrl_c_cancels_image_retrieval_run`, is
// `#[cfg(unix)]`, so on Windows the function is unreferenced and `-D warnings`
// (which implies `-D dead-code`) fails the build. Gated the same way as
// `run_with_sigint` and `Shutdown` above: the body still compiles and
// type-checks on Windows, only the lint is silenced.
#[cfg_attr(not(unix), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_shutdown_gate_when_without_tokenizer(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
    shutdown: Shutdown,
    transition_probe: bool,
    child_exit_budget: Option<Duration>,
    extra_env: &[(&str, &str)],
    shutdown_ready: impl Fn() -> bool,
) -> RunResult {
    run_with_shutdown_gate_when_observed_policy(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        shutdown,
        transition_probe,
        child_exit_budget,
        extra_env,
        shutdown_ready,
        |_, _, _| {},
        false,
    )
}

/// Retain caller-labelled evidence explicitly before a shutdown-budget failure.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_shutdown_gate_when_observed(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
    shutdown: Shutdown,
    transition_probe: bool,
    child_exit_budget: Option<Duration>,
    extra_env: &[(&str, &str)],
    shutdown_ready: impl Fn() -> bool,
    on_shutdown_observed: impl FnOnce(&RunResult, serde_json::Value, bool),
) -> RunResult {
    run_with_shutdown_gate_when_observed_policy(
        h,
        profile_args,
        sigint_delay,
        required_run_starts,
        required_completed_requests,
        whole_process_group,
        shutdown,
        transition_probe,
        child_exit_budget,
        extra_env,
        shutdown_ready,
        on_shutdown_observed,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_with_shutdown_gate_when_observed_policy(
    h: &AIPerfHarness,
    profile_args: &str,
    sigint_delay: Duration,
    required_run_starts: usize,
    required_completed_requests: u64,
    whole_process_group: bool,
    shutdown: Shutdown,
    transition_probe: bool,
    child_exit_budget: Option<Duration>,
    extra_env: &[(&str, &str)],
    shutdown_ready: impl Fn() -> bool,
    on_shutdown_observed: impl FnOnce(&RunResult, serde_json::Value, bool),
    inject_tokenizer: bool,
) -> RunResult {
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    let completed_before_spawn = completed.get();
    let bin = exec_binary();

    let mut full_args = vec!["profile".to_string()];
    for a in profile_args.split_whitespace() {
        full_args.push(a.to_string());
    }
    full_args.push("--artifact-dir".to_string());
    full_args.push(h.artifact_dir.path().display().to_string());
    if inject_tokenizer {
        full_args.push("--tokenizer".to_string());
        full_args.push(if transition_probe {
            "builtin".to_owned()
        } else {
            default_tokenizer()
        });
    }

    let mut cmd = Command::new(&bin);
    cmd.args(&full_args);
    cmd.envs(extra_env.iter().copied());
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(unix)]
    if whole_process_group {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));

    // Incremental capture permits waiting for profiling without blocking either pipe.
    let out_buf = Arc::new(Mutex::new(String::new()));
    let err_buf = Arc::new(Mutex::new(String::new()));

    let out_pipe = child.stdout.take().expect("child stdout");
    let err_pipe = child.stderr.take().expect("child stderr");

    let out_buf_t = Arc::clone(&out_buf);
    let out_thread = std::thread::spawn(move || capture_shutdown_pipe(out_pipe, out_buf_t));
    let err_buf_t = Arc::clone(&err_buf);
    let err_thread = std::thread::spawn(move || capture_shutdown_pipe(err_pipe, err_buf_t));

    // The hard deadline prevents a hung child from wedging the test.
    let hard_deadline =
        Instant::now() + Duration::from_secs(if transition_probe { 20 } else { 120 });

    if required_run_starts > 0 {
        loop {
            let started_runs = {
                let o = out_buf.lock().unwrap();
                let e = err_buf.lock().unwrap();
                o.matches(RUN_STARTED).count() + e.matches(RUN_STARTED).count()
            };
            if started_runs >= required_run_starts {
                break;
            }
            if child.try_wait().expect("try_wait").is_some() {
                break;
            }
            if Instant::now() >= hard_deadline {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }

    if required_completed_requests > 0 {
        let completed_base = if transition_probe {
            completed_before_spawn
        } else {
            completed.get()
        };
        let completed_target = completed_base.saturating_add(required_completed_requests);
        while completed.get() < completed_target {
            if child
                .try_wait()
                .expect("try_wait before productive SIGINT")
                .is_some()
                || Instant::now() >= hard_deadline
            {
                let _ = child.kill();
                let _ = child.wait();
                panic!("no completed mock requests before SIGINT");
            }
            std::thread::sleep(Duration::from_millis(if transition_probe { 1 } else { 50 }));
        }
    }

    while !shutdown_ready() {
        if child
            .try_wait()
            .expect("try_wait before causal SIGINT")
            .is_some()
            || Instant::now() >= hard_deadline
        {
            let _ = child.kill();
            let status = child.wait().expect("wait after causal gate failure");
            out_thread.join().ok();
            err_thread.join().ok();
            panic!(
                "shutdown observation was not reached: {status}\nstdout:\n{}\nstderr:\n{}",
                out_buf.lock().unwrap(),
                err_buf.lock().unwrap()
            );
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    std::thread::sleep(sigint_delay);

    let signal_at = Instant::now();
    send_shutdown(&child, whole_process_group, shutdown);
    if matches!(shutdown, Shutdown::DoubleInterrupt) {
        std::thread::sleep(Duration::from_millis(30));
        send_shutdown(&child, whole_process_group, Shutdown::Interrupt);
    }

    let status = loop {
        match child.try_wait().expect("try_wait after SIGINT") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    };

    let child_exit_elapsed = signal_at.elapsed();
    let joins_started = Instant::now();
    let stdout_bytes = out_thread.join().expect("capture original shutdown stdout");
    let stderr_bytes = err_thread.join().expect("capture original shutdown stderr");
    let stdio_join_elapsed = joins_started.elapsed();

    let stdout = Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let stderr = Arc::try_unwrap(err_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_code = status.code().unwrap_or(-1);
    let total_since_signal = signal_at.elapsed();
    let budget = child_exit_budget.unwrap_or(Duration::from_secs(3));
    // Pipe joins are harness work; child exit was observed before either join.
    let elapsed = child_exit_elapsed;
    let shutdown_observation = serde_json::json!({
        "child_exit_elapsed_ns": child_exit_elapsed.as_nanos().to_string(),
        "stdio_join_elapsed_ns": stdio_join_elapsed.as_nanos().to_string(),
        "total_since_signal_ns": total_since_signal.as_nanos().to_string(),
        "budget_elapsed_ns": elapsed.as_nanos().to_string(),
        "budget_ns": budget.as_nanos().to_string(),
        "exact_fold_environment": extra_env.iter().find_map(|(key, value)|
            (*key == "AIPERF_RUNTIME_EXACT_FOLD").then_some(*value)),
    });
    let result = RunResult {
        exit_code,
        stdout,
        stderr,
        stdout_bytes: Some(stdout_bytes),
        stderr_bytes: Some(stderr_bytes),
        artifacts: ArtifactReader {
            dir: h.artifact_dir.path().to_path_buf(),
        },
    };
    finish_shutdown(
        result,
        budget,
        elapsed,
        shutdown_observation,
        on_shutdown_observed,
    )
}

fn finish_shutdown(
    result: RunResult,
    budget: Duration,
    elapsed: Duration,
    observation: serde_json::Value,
    on_shutdown_observed: impl FnOnce(&RunResult, serde_json::Value, bool),
) -> RunResult {
    on_shutdown_observed(&result, observation, elapsed >= budget);
    assert!(
        elapsed < budget,
        "cancellation exceeded {budget:?}: {elapsed:?}\nstdout:\n{}\nstderr:\n{}",
        result.stdout,
        result.stderr,
    );
    result
}

/// Send SIGINT to the child so aiperf's handler can flush partial artifacts.
#[cfg(unix)]
fn send_shutdown(child: &std::process::Child, whole_process_group: bool, shutdown: Shutdown) {
    use nix::sys::signal::{Signal, kill, killpg};
    use nix::unistd::Pid;
    let pid = Pid::from_raw(child.id() as i32);
    let signal = match shutdown {
        Shutdown::Terminate => Signal::SIGTERM,
        Shutdown::Interrupt | Shutdown::DoubleInterrupt => Signal::SIGINT,
    };
    let _ = if whole_process_group {
        killpg(pid, signal)
    } else {
        kill(pid, signal)
    };
}

/// Windows lacks POSIX SIGINT; the graceful-cancel test early-returns there, so
/// this stub is never invoked at runtime — it exists only so the crate compiles.
#[cfg(not(unix))]
fn send_shutdown(_child: &std::process::Child, _whole_process_group: bool, _shutdown: Shutdown) {}

/// Ctrl+C cancels the phase: like the oracle's phase-cancelled credit,
/// a request the signal abandons produces no
/// record. Every exported record is a completed request, on the fold path and
/// on the retained-record path (`AIPERF_RUNTIME_EXACT_FOLD=0`) alike.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_abandoned_requests_leave_no_record_in_either_capture_mode() {
    for exact_fold in ["1", "0"] {
        let h = AIPerfHarness::new_with(tuned_mock_config(600.0, 5.0)).await;
        // The exit budget follows the file's debug/release convention (see
        // run_with_sigint_exit_budget): the artifact flush after SIGINT
        // outlasts a flat 3s on loaded debug lanes, and the 120s hard
        // deadline still catches a truly wedged cancellation.
        let exit_budget = Duration::from_secs(if cfg!(debug_assertions) { 10 } else { 3 });
        let r = run_with_shutdown_gate(
            &h,
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --benchmark-duration 30 --concurrency 4 --random-seed 42 --osl 4 \
                 --export-level raw --ui none",
                h.mock.url
            ),
            Duration::from_millis(300),
            1,
            4,
            false,
            Shutdown::Interrupt,
            false,
            Some(exit_budget),
            &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
        );
        assert!(
            r.artifacts.was_cancelled(),
            "exact_fold={exact_fold}: report:\n{}",
            r.artifacts.json()
        );
        let records = r.artifacts.jsonl();
        assert!(
            !records.is_empty(),
            "exact_fold={exact_fold}: no completed records"
        );
        for record in &records {
            assert!(
                record.get("error").is_none_or(serde_json::Value::is_null),
                "exact_fold={exact_fold}: an abandoned request left a record: {record}"
            );
        }
        let report = r.artifacts.json();
        assert_eq!(
            report["request_count"]["avg"].as_f64(),
            Some(records.len() as f64),
            "exact_fold={exact_fold}: {report}"
        );
        assert!(
            report["error_request_count"].is_null(),
            "exact_fold={exact_fold}: abandoned requests counted as errors: {report}"
        );
        assert!(
            r.artifacts
                .raw_records()
                .iter()
                .all(|raw| raw.get("error").is_none_or(serde_json::Value::is_null)),
            "exact_fold={exact_fold}: an abandoned request left a raw record"
        );
    }
}

fn assert_partial_results(r: &RunResult, exit_code: i32) {
    assert_partial_results_with_inputs(r, exit_code, true);
}

fn assert_partial_results_with_inputs(r: &RunResult, exit_code: i32, inputs_exported: bool) {
    assert_eq!(
        r.exit_code, exit_code,
        "stdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert!(
        r.artifacts.was_cancelled(),
        "report:\n{}",
        r.artifacts.json()
    );
    // The oracle prints the end-of-run summary only when profiling recorded
    // a successful request; otherwise it prints its exit error ("No profile
    // results" before any completion, "All N ... failed" when all failed).
    let profiled = r
        .artifacts
        .json()
        .get("request_count")
        .and_then(|metric| metric.get("avg"))
        .and_then(serde_json::Value::as_f64)
        .is_some_and(|count| count > 0.0);
    if profiled {
        assert!(r.stdout.contains("CLI Command:"), "stdout:\n{}", r.stdout);
        assert!(
            r.stdout.contains("cancelled early"),
            "stdout:\n{}",
            r.stdout
        );
    } else {
        assert!(!r.stdout.contains("CLI Command:"), "stdout:\n{}", r.stdout);
        assert!(
            (r.stdout.contains("No profile results to export")
                || r.stdout.contains("inference request(s) failed"))
                && r.stdout.contains("Log File:"),
            "stdout:\n{}",
            r.stdout
        );
    }
    assert!(
        !r.output().contains("AIPerf run failed"),
        "output:\n{}",
        r.output()
    );
    for name in [
        "aiperf-v2.json",
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
    ] {
        assert!(r.artifacts.dir.join(name).is_file(), "missing {name}");
    }
    assert_eq!(
        r.artifacts.dir.join("inputs.json").is_file(),
        inputs_exported,
        "inputs.json must follow the dataset export policy"
    );
    for entry in std::fs::read_dir(&r.artifacts.dir).unwrap() {
        assert!(
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".shard-")
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn test_sigterm_default_workers_writes_partial_results() {
    for whole_group in [false, true] {
        let h = AIPerfHarness::new().await;
        let r = run_with_shutdown(
            &h,
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 20 --concurrency 4 --random-seed 42 --osl 100 --ui none",
                h.mock.url
            ),
            Duration::from_millis(250),
            1,
            3,
            whole_group,
            Shutdown::Terminate,
        );
        assert_partial_results(&r, 143);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn test_double_ctrl_c_default_workers_preserves_aggregate_artifacts() {
    // A second Ctrl+C skips drain but preserves partial exports and their
    // single-run reporting outcome (0 when clean). Native does not emulate
    // the oracle's destructive SIGKILL or discard the completed artifacts.
    let h = AIPerfHarness::new().await;
    let r = run_with_shutdown(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
         --benchmark-duration 20 --concurrency 4 --random-seed 42 --osl 100 --ui simple",
            h.mock.url
        ),
        Duration::from_millis(250),
        1,
        3,
        true,
        Shutdown::DoubleInterrupt,
    );
    assert_partial_results(&r, 0);
    assert_no_native_cancel_action_lines(&r);
}

/// Warmup is excluded from profiling, so interrupting it leaves the profiling
/// result list empty. The refresh oracle's shutdown reporting then prints
/// "No profile results to export", publishes no summary export, and exits 1
/// (`_print_post_benchmark_info_and_metrics`); raw record lanes already
/// flushed keep their warmup rows.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_during_warmup_matches_oracle_no_results_exit() {
    for workers in ["", "--workers-max 4", "--workers-max 1"] {
        let h = AIPerfHarness::new().await;
        let r = run_with_sigint_exit_budget(
            &h,
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
                 --request-count 1000 --warmup-request-count 1000 --concurrency 4 \
                 --random-seed 42 --osl 100 --ui simple {workers}",
                h.mock.url
            ),
            Duration::ZERO,
            1,
            3,
            false,
        );
        assert_eq!(
            r.exit_code, 1,
            "the oracle's no-results reporting guard exits 1\nstdout:\n{}\nstderr:\n{}",
            r.stdout, r.stderr
        );
        assert_no_native_cancel_action_lines(&r);
        let output = r.output();
        assert!(
            output.contains("No profile results to export"),
            "missing the oracle's no-results exit error: {output}"
        );
        assert!(output.contains("Log File:"), "{output}");
        // The oracle returns before ExporterManager: no user-facing summary,
        // console, or readiness marker.
        for name in [
            "profile_export_aiperf.json",
            "profile_export_aiperf.csv",
            "profile_export_console.txt",
            ".aiperf_results_ready.json",
        ] {
            assert!(
                !r.artifacts.dir.join(name).exists(),
                "cancel-during-warmup must not publish {name}"
            );
        }
        // `inputs.json` is a dataset-preparation artifact the oracle's dataset
        // manager writes before the run, not a report export.
        assert!(
            r.artifacts.dir.join("inputs.json").is_file(),
            "the dataset inputs.json should remain"
        );
        // The internal native-v2 report is diagnostics, not a user-facing export.
        assert!(
            r.artifacts.dir.join("aiperf-v2.json").is_file(),
            "the internal native-v2 report should remain"
        );
        // Per-record exports retain warmup rows; none may be profiling.
        let records = r.artifacts.jsonl();
        assert!(!records.is_empty(), "warmup records were discarded");
        assert!(
            records
                .iter()
                .all(|record| record["metadata"]["benchmark_phase"] == "warmup"),
            "profiling unexpectedly started: {records:?}"
        );
        // Only the warmup phase ran, so the oracle writes no phase
        // bundle at all — no manifest with a fabricated null-timestamp
        // profiling entry, and no per-phase export directories.
        assert!(
            r.artifacts.find_file("**/phase_manifest.json").is_none(),
            "cancel-during-warmup must not leave a phase manifest"
        );
        assert!(
            r.artifacts.find_file("**/phases/**").is_none(),
            "cancel-during-warmup must not write per-phase exports"
        );
        // No shard-owned lane may be left behind by the cancelled run.
        for entry in std::fs::read_dir(&r.artifacts.dir).unwrap() {
            assert!(
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".shard-"),
                "cancel-during-warmup left an orphan shard lane"
            );
        }
    }
}

/// A single public Ctrl-C near warmup completion must not strand a fixed
/// readiness peer. Deterministic runtime coverage owns the exact skew proof.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_fixed_schedule_after_warmup_default_and_four_workers() {
    assert_fixed_after_warmup_cancellation(false).await;
}

/// Positive control: interrupt only after the first fixed wave completes while
/// every remaining trace entry is still waiting on a distant scheduled target.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_fixed_schedule_productive_wait_default_and_four_workers() {
    assert_fixed_after_warmup_cancellation(true).await;
}

#[cfg(unix)]
async fn assert_fixed_after_warmup_cancellation(productive_fixed_wait: bool) {
    assert!(std::thread::available_parallelism().unwrap().get() >= 2);
    for workers in [None, Some(4)] {
        let h = AIPerfHarness::new_with(tuned_mock_config(20.0, 0.0)).await;
        let fixture = tempfile::tempdir().unwrap();
        let trace = write_jsonl(
            fixture.path(),
            "cancel-fixed.jsonl",
            &(0..8)
                .map(|index| {
                    serde_json::json!({
                        "session_id": format!("cancel-trace-{index}"),
                        "timestamp": if index < 4 { 5000 } else { 35000 },
                        "text_input": format!("prompt {index}"),
                        "output_length": 1
                    })
                })
                .collect::<Vec<_>>(),
        );
        let mut config = serde_json::json!({
            "schemaVersion": "2.0", "randomSeed": 42,
            "runtime": {"ui": "simple"},
            "benchmark": {
                "model": "gpt-4", "tokenizer": {"name": "builtin", "revision": "main", "trust_remote_code": false, "apply_chat_template": false},
                "endpoint": {"type": "chat", "url": h.mock.url, "streaming": true},
                "dataset": {"type": "file", "format": "mooncake_trace", "path": trace, "entries": 8},
                "phases": [
                    {"name": "warmup", "kind": "warmup", "type": "concurrency", "concurrency": 4, "requests": 8},
                    {"name": "profiling", "kind": "profiling", "type": "fixed_schedule", "auto_offset": true}
                ],
                "artifacts": {"raw": true, "records": ["jsonl"]}
            }
        });
        if let Some(workers) = workers {
            config["runtime"]["workers"] = serde_json::Value::from(workers);
        }
        let config_path = fixture.path().join("cancel-fixed.json");
        std::fs::write(&config_path, config.to_string()).unwrap();
        // Eight warmup requests, then (productive wait) the first fixed wave of
        // four; fixed replay sends no prewarm. Keep the authored default omitted.
        let completed_target = if productive_fixed_wait { 8 + 4 } else { 8 };
        let r = run_with_shutdown_gate(
            &h,
            &format!(
                "--config {} --log-level info --no-gpu-telemetry --no-auto-plot",
                config_path.display()
            ),
            if productive_fixed_wait {
                Duration::from_millis(50)
            } else {
                Duration::ZERO
            },
            0,
            completed_target,
            false,
            Shutdown::Interrupt,
            true,
            // Parallel mocks and worker processes contend during teardown. Budget
            // observed exit before reader joins, below the remaining 30s fixed wait;
            // exit 0 and cancelled artifacts independently pin SIGINT.
            Some(Duration::from_secs(10)),
            &[],
        );
        if productive_fixed_wait {
            // External Mooncake inputs are intentionally not projected to inputs.json.
            assert_partial_results_with_inputs(&r, 0, false);
        } else {
            // Interrupted after warmup and before any fixed-schedule record:
            // the profiling result list is empty, so the no-results
            // guard owns the exit (1) and no summary export is published —
            // the same terminal as a cancel during warmup.
            assert_no_profile_results_terminal(&r);
        }
        assert_no_native_cancel_action_lines(&r);
        let topology = &r.artifacts.native_json()["run"];
        // An authored count runs as authored; the default is the CPU-derived
        // worker formula (centralized dispatch has no corpus cap).
        let expected_workers = match workers {
            Some(workers) => serde_json::Value::from(workers),
            None => topology["requested_workers"].clone(),
        };
        assert_eq!(topology["executed_workers"], expected_workers, "{topology}");
        let output = format!("{}{}", r.stdout, r.stderr);
        assert_eq!(output.matches(RUN_STARTED).count(), 1, "{output}");
        assert_eq!(
            output.matches("Initialized 2 phase(s)").count(),
            1,
            "{output}"
        );
        for announcement in [
            "AIPerf System is PROFILING",
            "All credits completed",
            "Phase warmup (warmup) started |",
            "Phase warmup (warmup) sending complete |",
            "Phase warmup (warmup) complete |",
            "Phase profiling (profiling) started |",
            "Phase profiling (profiling) sending complete |",
            "Phase profiling (profiling) complete |",
        ] {
            assert!(
                output.matches(announcement).count() <= 1,
                "duplicate {announcement}: {output}"
            );
        }
        assert!(
            !output.contains("partial report drain timed out"),
            "{output}"
        );
        let raw = r.artifacts.raw_records();
        let records = r.artifacts.jsonl();
        assert!(!records.is_empty(), "completed warmup rows were discarded");
        assert_eq!(raw.len(), records.len());
        assert!(
            records.iter().any(|row| {
                row["metadata"]["benchmark_phase"] == "warmup" && row["error"].is_null()
            }),
            "successful warmup records were discarded"
        );
        let fixed_rows: Vec<_> = raw
            .iter()
            .filter(|row| row["metadata"]["benchmark_phase"] == "profiling")
            .collect();
        if productive_fixed_wait {
            assert_eq!(fixed_rows.len(), 4, "first fixed wave missing: {raw:?}");
            assert_eq!(
                output.matches("AIPerf System is PROFILING").count(),
                1,
                "{output}"
            );
            assert!(
                fixed_rows
                    .iter()
                    .all(|row| row["status"] == 200 && row["metadata"]["was_cancelled"] == false)
            );
        }
        eprintln!(
            "Ctrl-C workers={workers:?} productive_fixed_wait={productive_fixed_wait} completed_target={completed_target} records={} fixed_rows={} topology={topology}",
            records.len(),
            fixed_rows.len()
        );
    }
}

/// The no-results terminal: a cancelled run whose profiling phase
/// recorded nothing exits 1 with the oracle's "No profile results to export"
/// error and publishes no user-facing summary export, console summary, or
/// readiness marker. The internal native-v2 report remains as diagnostics.
/// This is a recorded divergence from the oracle in phase orchestration.
#[cfg(unix)]
pub(crate) fn assert_no_profile_results_terminal(r: &RunResult) {
    assert_eq!(
        r.exit_code, 1,
        "the no-results reporting guard exits 1\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    let output = r.output();
    assert!(
        output.contains("No profile results to export") && output.contains("Log File:"),
        "missing the no-results exit error: {output}"
    );
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !r.artifacts.dir.join(name).exists(),
            "a cancelled run with no profiling record must not publish {name}"
        );
    }
    assert!(
        r.artifacts.dir.join("aiperf-v2.json").is_file(),
        "the internal native-v2 report should remain"
    );
    for entry in std::fs::read_dir(&r.artifacts.dir).unwrap() {
        assert!(
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".shard-"),
            "the cancelled run left an orphan shard lane"
        );
    }
}

fn assert_no_native_cancel_action_lines(r: &RunResult) {
    let output = format!("{}{}", r.stdout, r.stderr);
    for notice in [
        "Cancelling… (press Ctrl-C again to skip drain)",
        "Skipping drain; saving partial results…",
    ] {
        assert!(!output.contains(notice), "{output}");
    }
}

/// Ctrl+C triggers graceful cancellation, writes all output files, and sets
/// was_cancelled=True.
#[tokio::test]
async fn test_ctrl_c_graceful_cancel_writes_results() {
    // Windows uses CTRL_C_EVENT/CTRL_BREAK_EVENT instead of POSIX SIGINT; graceful
    // Ctrl+C cancellation is not supported there.
    if cfg!(target_os = "windows") {
        return;
    }

    let h = AIPerfHarness::new().await;
    let r = run_with_sigint_exit_budget(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 20 --concurrency 5 --random-seed 42 --osl 100 \
             --ui simple",
            h.mock.url
        ),
        Duration::from_millis(250),
        1,
        3,
        false,
    );

    assert_partial_results(&r, 0);
    assert_no_native_cancel_action_lines(&r);
    assert!(
        r.artifacts.find_file("**/*aiperf.json").is_some(),
        "JSON export should exist; exit_code={}\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
    assert!(
        !r.artifacts.json().is_null(),
        "JSON export should not be null"
    );
    assert!(!r.artifacts.csv().is_empty(), "CSV export should exist");
    let jsonl = r.artifacts.jsonl();
    assert!(!r.artifacts.inputs().is_null(), "Inputs file should exist");

    assert!(
        r.artifacts.was_cancelled(),
        "was_cancelled flag should be True after Ctrl+C; exit_code={}\nstdout:\n{}\nstderr:\n{}\nreport:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr,
        r.artifacts.json()
    );

    assert!(!jsonl.is_empty(), "Should have some completed requests");

    for record in &jsonl {
        assert!(
            record.get("metrics").is_some(),
            "Record should have metrics"
        );
    }
}

/// A CANCELLED run without a summary prints the oracle's exit-error
/// fallback — "All N inference request(s) failed" when every completed
/// request failed — in the exit-errors panel in place of the console summary
/// no run without a success ever sends. Until now this arm
/// (`FailureDiagnostics::without_summary` in profile.rs, with the parent's
/// `terminal.cancelled && console_summary.is_none()` gate) was unit-tested
/// only; this drives it through the spawned binary with real completions
/// before the signal.
///
/// Why policy cancellation, not server errors: a cancelled run whose
/// completed requests all REALLY failed classifies FAILED
/// (`all_requests_failed` in `aiperf_engine::runtime::coordinator`'s terminal
/// selection), so the fallback's
/// all-failed arm is reachable only when the run is CANCELLED-classified with
/// `error_request_count > 0` and zero successes. The process exit does not
/// discriminate the arms — a single-run cancellation exits the oracle's
/// shutdown-reporting outcome, which is 1 for both the no-records and the
/// all-failed arm — so the assertions below lean on the panel's
/// Service/Operation and the stderr classification line, not the exit code.
/// `--request-cancellation-rate 100` makes every
/// completed request a policy cancellation, which `error_request_count` counts
/// (`Capabilities::UNSUCCESSFUL`), and `classify_request_outcome` maps to
/// `all_requests_cancelled` — the one outcome that keeps a Ctrl+C run on the
/// Cancelled arm. The message itself is the oracle's count-driven text,
/// reproduced byte-for-byte.
///
/// The productivity gate counts the mock's raw request captures rather than
/// its `requests_total{status="200"}` metric: policy-cancelled requests are
/// sent (and captured) before the client abandons them, so the gate proves
/// completions happened before the signal without a wall-clock sleep.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_all_failed_run_prints_all_requests_failed_fallback() {
    // Every dispatched request is policy-cancelled ~1ms after send: the run
    // reaches the Cancelled terminal with `error_request_count > 0`, zero
    // successes, and no console summary. The tuned mock's 1500ms TTFT
    // dominates any build speed, so the 1ms cancellation window always wins
    // (the zero-latency fast mock raced it in release — a fast response can
    // land inside the window and succeed, breaking the zero-success
    // invariant; `tuned_mock_config(1500.0, 5.0)` is the repo's deterministic
    // all-cancelled pattern, test_request_cancellation.rs).
    let h = AIPerfHarness::new_with(MockServerConfig {
        random_seed: Some(7),
        // Off by default; this test's productivity gate reads the store.
        request_capture_capacity: 1024,
        ..tuned_mock_config(1500.0, 5.0)
    })
    .await;

    let mut cmd = Command::new(exec_binary());
    cmd.args([
        "profile".to_owned(),
        "--model".to_owned(),
        DEFAULT_MODEL.to_owned(),
        "--url".to_owned(),
        h.mock.url.clone(),
        "--endpoint-type".to_owned(),
        "chat".to_owned(),
        "--streaming".to_owned(),
        "--benchmark-duration".to_owned(),
        "20".to_owned(),
        "--concurrency".to_owned(),
        "4".to_owned(),
        "--random-seed".to_owned(),
        "7".to_owned(),
        "--osl".to_owned(),
        "100".to_owned(),
        "--request-cancellation-rate".to_owned(),
        "100".to_owned(),
        "--request-cancellation-delay".to_owned(),
        "0.001".to_owned(),
        "--ui".to_owned(),
        "simple".to_owned(),
        "--artifact-dir".to_owned(),
        h.artifact_dir.path().display().to_string(),
        "--tokenizer".to_owned(),
        default_tokenizer(),
    ]);
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn aiperf: {e}"));

    let out_buf = Arc::new(Mutex::new(String::new()));
    let err_buf = Arc::new(Mutex::new(String::new()));
    let mut out_pipe = child.stdout.take().expect("child stdout");
    let mut err_pipe = child.stderr.take().expect("child stderr");
    let out_buf_t = Arc::clone(&out_buf);
    let out_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match out_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => out_buf_t
                    .lock()
                    .unwrap()
                    .push_str(&String::from_utf8_lossy(&chunk[..n])),
            }
        }
    });
    let err_buf_t = Arc::clone(&err_buf);
    let err_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match err_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => err_buf_t
                    .lock()
                    .unwrap()
                    .push_str(&String::from_utf8_lossy(&chunk[..n])),
            }
        }
    });

    // Wait for the run to start and for three requests to reach the mock,
    // then interrupt. Policy-cancelled requests are still sent (the client
    // abandons them ~1ms later), so every one lands in the capture store and
    // this gate cannot miss completions the way a status metric can.
    let hard_deadline = Instant::now() + Duration::from_secs(120);
    loop {
        let started = {
            let out = out_buf.lock().unwrap();
            let err = err_buf.lock().unwrap();
            out.contains(RUN_STARTED) || err.contains(RUN_STARTED)
        };
        let dispatched_seen = h
            .mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .count();
        if started && dispatched_seen >= 3 {
            break;
        }
        if child.try_wait().expect("try_wait").is_some() {
            let stdout = out_buf.lock().unwrap().clone();
            let stderr = err_buf.lock().unwrap().clone();
            panic!(
                "run exited before three dispatched requests (captures={dispatched_seen}):\n\
                 stdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }
        assert!(
            Instant::now() < hard_deadline,
            "no dispatched requests before the deadline:\nstdout:\n{}\nstderr:\n{}",
            out_buf.lock().unwrap(),
            err_buf.lock().unwrap()
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(Duration::from_millis(250));
    let signal_at = Instant::now();
    send_shutdown(&child, false, Shutdown::Interrupt);
    let status = loop {
        match child.try_wait().expect("try_wait after SIGINT") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    };
    // Child-observed exit, measured before the reader joins: joining the
    // capture threads after the wait can spend seconds draining a loaded
    // parent's buffered output, and asserting `signal_at.elapsed()` past
    // them charges that drain to the child — the loaded-parent
    // pattern (a loaded parent measured 3.02-6.24s false overruns). The budget follows
    // the `run_with_sigint_exit_budget` convention in this file:
    // 10s debug / 3s release, both far below the 20s workload's ignored-SIGINT
    // window.
    let exit_elapsed = signal_at.elapsed();
    out_thread.join().ok();
    err_thread.join().ok();
    let stdout = Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let stderr = Arc::try_unwrap(err_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_budget = Duration::from_secs(if cfg!(debug_assertions) { 10 } else { 3 });
    assert!(
        exit_elapsed < exit_budget,
        "cancellation exceeded {exit_budget:?}: {exit_elapsed:?}"
    );
    let r = RunResult {
        exit_code: status.code().unwrap_or(-1),
        stdout,
        stderr,
        stdout_bytes: None,
        stderr_bytes: None,
        artifacts: ArtifactReader {
            dir: h.artifact_dir.path().to_path_buf(),
        },
    };

    assert_eq!(
        r.exit_code, 1,
        "the oracle's all-requests-failed reporting guard exits 1\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    let report = r.artifacts.native_json();
    assert_eq!(
        report["summary"]["was_cancelled"].as_bool(),
        Some(true),
        "the native report retains the cancellation outcome after the oracle's \
         zero-success guard skips profile_export_aiperf.json: {report}"
    );
    // The Cancelled classification, not the failed one.
    assert!(
        !r.output().contains("AIPerf run failed"),
        "the cancelled fallback must not classify as a failure:\n{}",
        r.output()
    );
    // No summary: a run with zero successful requests sends none...
    assert!(!r.stdout.contains("CLI Command:"), "stdout:\n{}", r.stdout);
    // ...so the parent re-creates the oracle controller's own exit error.
    let errors = report
        .pointer("/metrics/error_request_count/series/0/stats/total")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    assert!(
        errors >= 1.0,
        "the cancelled run must record its (policy-cancelled) error completions: {report}"
    );
    // With zero successes the success counter is absent from the report
    // rather than pinned at 0.0 (the accumulator emits no empty metric).
    let successes = report
        .pointer("/metrics/request_count/series/0/stats/total")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    assert_eq!(
        successes, 0.0,
        "no request may succeed in this run: {report}"
    );
    for name in [
        "profile_export_aiperf.json",
        "profile_export_aiperf.csv",
        "profile_export_console.txt",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !r.artifacts.dir.join(name).exists(),
            "the zero-success cancellation guard must not publish {name}"
        );
    }
    // The fallback is the oracle controller's OWN exit error: the panel must
    // name system_controller / export_results, not the failed run's
    // all_requests_failed arm.
    assert!(
        r.stdout.contains("Service: system_controller"),
        "the fallback names the oracle's own service:\n{}",
        r.stdout
    );
    assert!(
        r.stdout.contains("Operation: export_results"),
        "the fallback names the oracle's own operation:\n{}",
        r.stdout
    );
    // The panel body is textwrap-filled and bordered, so match the message on
    // whitespace-normalized text with the border bars stripped. The full
    // sentence is the oracle's, verbatim.
    let flat = r
        .stdout
        .replace('│', " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        flat.contains(&format!(
            "All {errors:.0} inference request(s) failed. No successful responses were \
             collected \u{2014} check the server URL, endpoint path, and response format. \
             See prior log output for per-request error details."
        )),
        "the panel must carry the oracle's all-failed exit error verbatim, with the \
         run's recorded error count ({errors:.0}):\n{}",
        r.stdout
    );
    assert!(
        r.stdout.contains("AIPerf System Exit Errors"),
        "the exit-errors panel must render:\n{}",
        r.stdout
    );
    assert!(
        r.stdout.contains("Log File:"),
        "the Log File line follows the panel:\n{}",
        r.stdout
    );
}

/// A closed stdout reader (`| head -0`) must not replace the authoritative
/// cancelled classification or skip artifact ownership publication.
/// The drainer closes the read end right after the run-start
/// line lands, so every later stdout write — the cancelled-arm results
/// summary echo and the cancelled notice — deterministically hits EPIPE.
/// A panicking presentation write would exit 101 and strand
/// `.aiperf_artifact_ownership.json`; the best-effort arm exits the
/// single-run reporting outcome (0) with the ownership artifact published.
/// Closing after run start (not at spawn) keeps the event reader's own
/// run-started line out of scope.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_with_closed_stdout_preserves_classification_and_ownership() {
    let h = AIPerfHarness::new().await;
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    let completed_before_spawn = completed.get();
    let bin = exec_binary();
    let mut cmd = Command::new(&bin);
    cmd.args([
        "profile".to_owned(),
        "--model".to_owned(),
        DEFAULT_MODEL.to_owned(),
        "--url".to_owned(),
        h.mock.url.clone(),
        "--endpoint-type".to_owned(),
        "chat".to_owned(),
        "--streaming".to_owned(),
        "--benchmark-duration".to_owned(),
        "20".to_owned(),
        "--concurrency".to_owned(),
        "5".to_owned(),
        "--random-seed".to_owned(),
        "42".to_owned(),
        "--osl".to_owned(),
        "100".to_owned(),
        "--ui".to_owned(),
        "none".to_owned(),
        "--artifact-dir".to_owned(),
        h.artifact_dir.path().display().to_string(),
        "--tokenizer".to_owned(),
        default_tokenizer(),
    ]);
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));

    let out_buf = Arc::new(Mutex::new(String::new()));
    let err_buf = Arc::new(Mutex::new(String::new()));
    let mut out_pipe = child.stdout.take().expect("child stdout");
    let mut err_pipe = child.stderr.take().expect("child stderr");

    let (closed_tx, closed_rx) = std::sync::mpsc::channel::<()>();
    let out_buf_t = Arc::clone(&out_buf);
    let out_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match out_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let s = String::from_utf8_lossy(&chunk[..n]);
                    let mut buf = out_buf_t.lock().unwrap();
                    buf.push_str(&s);
                    let started = buf.contains(RUN_STARTED);
                    drop(buf);
                    if started {
                        break;
                    }
                }
            }
        }
        drop(out_pipe);
        let _ = closed_tx.send(());
    });
    let err_buf_t = Arc::clone(&err_buf);
    let err_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match err_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let s = String::from_utf8_lossy(&chunk[..n]);
                    err_buf_t.lock().unwrap().push_str(&s);
                }
            }
        }
    });

    let hard_deadline = Instant::now() + Duration::from_secs(120);

    // Wait for the drainer to observe run start and close the reader.
    loop {
        if closed_rx.try_recv().is_ok() {
            break;
        }
        if child
            .try_wait()
            .expect("try_wait before run start")
            .is_some()
        {
            let status = child.wait().expect("wait after early exit");
            let stdout = out_buf.lock().unwrap().clone();
            let stderr = err_buf.lock().unwrap().clone();
            panic!(
                "profile exited before run start: {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }
        if Instant::now() >= hard_deadline {
            let _ = child.kill();
            let _ = child.wait();
            let stdout = out_buf.lock().unwrap().clone();
            let stderr = err_buf.lock().unwrap().clone();
            panic!("run start never observed on stdout\nstdout:\n{stdout}\nstderr:\n{stderr}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    // Let the run turn productive so the cancelled report has content.
    let completed_target = completed_before_spawn.saturating_add(3);
    while completed.get() < completed_target {
        if child
            .try_wait()
            .expect("try_wait before productive SIGINT")
            .is_some()
            || Instant::now() >= hard_deadline
        {
            let _ = child.kill();
            let status = child.wait().expect("wait after productive-wait failure");
            let stdout = out_buf.lock().unwrap().clone();
            let stderr = err_buf.lock().unwrap().clone();
            panic!(
                "no completed mock requests before SIGINT: {status:?}\nstdout:\n{stdout}\nstderr:\n{stderr}"
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }

    std::thread::sleep(Duration::from_millis(250));
    let signal_at = Instant::now();
    send_shutdown(&child, false, Shutdown::Interrupt);

    let status = loop {
        match child.try_wait().expect("try_wait after SIGINT") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    };

    out_thread.join().ok();
    err_thread.join().ok();
    let stdout = Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let stderr = Arc::try_unwrap(err_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_code = status.code().unwrap_or(-1);
    assert!(
        signal_at.elapsed() < Duration::from_secs(3),
        "cancellation exceeded 3 s: {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        signal_at.elapsed()
    );

    assert!(
        stdout.contains(RUN_STARTED),
        "the reader observed run start before closing\nstdout:\n{stdout}"
    );
    assert_eq!(
        exit_code, 0,
        "the cancelled classification must survive a closed stdout reader \
         (101 would mean a presentation write panicked on EPIPE)\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("failed printing to stdout"),
        "a stdout presentation write panicked on EPIPE\nstderr:\n{stderr}"
    );
    let artifacts = ArtifactReader {
        dir: h.artifact_dir.path().to_path_buf(),
    };
    // The stdout reader closed at run start, so the log file is the surface
    // that would carry a failed-run ERROR line.
    let run_log =
        std::fs::read_to_string(artifacts.dir.join("logs/aiperf.log")).unwrap_or_default();
    assert!(
        !stdout.contains("AIPerf run failed")
            && !stderr.contains("AIPerf run failed")
            && !run_log.contains("AIPerf run failed"),
        "the closed-stdout cancelled run must not become a failure\nstderr:\n{stderr}\nlog:\n{run_log}"
    );
    assert!(artifacts.was_cancelled(), "report:\n{}", artifacts.json());
    // profile.rs `ARTIFACT_OWNERSHIP_FILE`; published only when the outcome
    // stays Ok through the cancelled arm.
    assert!(
        artifacts
            .dir
            .join(".aiperf_artifact_ownership.json")
            .is_file(),
        "artifact ownership publication must survive the closed-stdout cancelled arm"
    );
    assert!(
        artifacts.dir.join("aiperf-v2.json").is_file(),
        "missing aiperf-v2.json"
    );
}

/// Spawn `aiperf profile` with stdout attached to a pipe whose read end is
/// already closed — a literal `| head -0` at spawn, so every
/// stdout write observes EPIPE from the first byte, the event reader's
/// run-started line included. stderr stays piped and is drained on a
/// thread for assertions. Returns the child, the stderr buffer, and the
/// drainer handle.
#[cfg(unix)]
fn spawn_profile_with_closed_stdout(
    h: &AIPerfHarness,
    profile_args: &str,
) -> (
    std::process::Child,
    Arc<Mutex<String>>,
    std::thread::JoinHandle<()>,
) {
    let bin = exec_binary();
    let mut full_args = vec!["profile".to_string()];
    for a in profile_args.split_whitespace() {
        full_args.push(a.to_string());
    }
    full_args.push("--artifact-dir".to_string());
    full_args.push(h.artifact_dir.path().display().to_string());
    full_args.push("--tokenizer".to_string());
    full_args.push(default_tokenizer());

    let mut cmd = Command::new(&bin);
    cmd.args(&full_args);
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdin(Stdio::null())
        .stderr(Stdio::piped());
    let (read_end, write_end) = std::io::pipe().expect("pipe");
    drop(read_end);
    cmd.stdout(Stdio::from(write_end));
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));

    let err_buf = Arc::new(Mutex::new(String::new()));
    let mut err_pipe = child.stderr.take().expect("child stderr");
    let err_buf_t = Arc::clone(&err_buf);
    let err_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match err_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    let s = String::from_utf8_lossy(&chunk[..n]);
                    err_buf_t.lock().unwrap().push_str(&s);
                }
            }
        }
    });
    (child, err_buf, err_thread)
}

/// Mirror of [`spawn_profile_with_closed_stdout`] with the pipe roles
/// swapped: stderr's read end is closed before spawn (the child's stderr
/// writes hit EPIPE from the first byte) while stdout is captured.
/// The failed-run status echo fires on the native event-reader
/// thread; a closed stderr must not kill it.
#[cfg(unix)]
fn spawn_profile_with_closed_stderr(
    h: &AIPerfHarness,
    profile_args: &str,
) -> (
    std::process::Child,
    Arc<Mutex<String>>,
    std::thread::JoinHandle<()>,
) {
    let bin = exec_binary();
    let mut full_args = vec!["profile".to_string()];
    for a in profile_args.split_whitespace() {
        full_args.push(a.to_string());
    }
    full_args.push("--artifact-dir".to_string());
    full_args.push(h.artifact_dir.path().display().to_string());
    full_args.push("--tokenizer".to_string());
    full_args.push(default_tokenizer());

    let mut cmd = Command::new(&bin);
    cmd.args(&full_args);
    cmd.env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("PYTHONUNBUFFERED", "1")
        .env("MALLOC_ARENA_MAX", "2")
        .stdin(Stdio::null())
        .stdout(Stdio::piped());
    let (read_end, write_end) = std::io::pipe().expect("pipe");
    drop(read_end);
    cmd.stderr(Stdio::from(write_end));
    let mut child = cmd
        .spawn()
        .unwrap_or_else(|e| panic!("failed to spawn `{bin}`: {e}"));

    let out_buf = Arc::new(Mutex::new(String::new()));
    let mut out_pipe = child.stdout.take().expect("child stdout");
    let out_buf_t = Arc::clone(&out_buf);
    let out_thread = std::thread::spawn(move || {
        let mut chunk = [0u8; 4096];
        loop {
            match out_pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    out_buf_t
                        .lock()
                        .unwrap()
                        .push_str(&String::from_utf8_lossy(&chunk[..n]));
                }
            }
        }
    });
    (child, out_buf, out_thread)
}

#[cfg(unix)]
fn assert_spawn_closed_stdout_terminal(
    err_thread: std::thread::JoinHandle<()>,
    err_buf: Arc<Mutex<String>>,
    status: std::process::ExitStatus,
    h: &AIPerfHarness,
    expected_exit: i32,
) {
    err_thread.join().ok();
    let stderr = Arc::try_unwrap(err_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, expected_exit,
        "the terminal classification must survive a spawn-closed stdout \
         (1 would mean a status echo panicked on EPIPE — a reader-thread \
         panic surfaces as exit 1 via main's dispatch)\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("failed printing to stdout") && !stderr.contains("panicked"),
        "a stdout status echo panicked on EPIPE\nstderr:\n{stderr}"
    );
    // Log lines go to stdout like the oracle's console handler, so with
    // stdout closed they are dropped there; `logs/aiperf.log` is the
    // surviving record of the run's classification and warnings.
    let artifacts = ArtifactReader {
        dir: h.artifact_dir.path().to_path_buf(),
    };
    let run_log =
        std::fs::read_to_string(artifacts.dir.join("logs/aiperf.log")).unwrap_or_default();
    assert!(
        !stderr.contains("AIPerf run failed") && !run_log.contains("AIPerf run failed"),
        "the closed-stdout run must not become a failure\nstderr:\n{stderr}\nlog:\n{run_log}"
    );
    // Pin the echo leg itself: the console export exists, so
    // the sink write must have failed on EPIPE and degraded to the
    // redacted warning — a revert of the warn-not-`?` arm (or a silently
    // swallowed echo) fails here even when classification holds.
    assert!(
        artifacts.dir.join("profile_export_console.txt").is_file(),
        "the summary echo's console export must exist"
    );
    assert!(
        run_log
            .lines()
            .any(|line| line.contains(" - WARNING - Could not display results summary")),
        "the failed echo must surface as the redacted warning in the run log\n\
         stderr:\n{stderr}\nlog:\n{run_log}"
    );
    // profile.rs `ARTIFACT_OWNERSHIP_FILE`; published only when the outcome
    // stays Ok through the presentation arm.
    assert!(
        artifacts
            .dir
            .join(".aiperf_artifact_ownership.json")
            .is_file(),
        "artifact ownership publication must survive the spawn-closed stdout"
    );
    assert!(
        artifacts.dir.join("aiperf-v2.json").is_file(),
        "missing aiperf-v2.json"
    );
}

/// Cancelled path: a reader closed AT SPAWN (`| head -0`) must
/// not strand the run — the event reader's status lines ride the quiet
/// emitter, so the cancelled terminal classification, the degraded
/// summary echo, and the ownership publication all survive with stdout
/// closed from the first byte. Run start cannot be observed on stdout
/// here; productivity comes from the mock metric alone.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_with_spawn_closed_stdout_preserves_classification_and_ownership() {
    let h = AIPerfHarness::new().await;
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    let completed_before_spawn = completed.get();
    let (mut child, err_buf, err_thread) = spawn_profile_with_closed_stdout(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 20 --concurrency 5 --random-seed 42 --osl 100 \
             --ui none",
            h.mock.url
        ),
    );

    let hard_deadline = Instant::now() + Duration::from_secs(120);
    let completed_target = completed_before_spawn.saturating_add(3);
    while completed.get() < completed_target {
        if child
            .try_wait()
            .expect("try_wait before productive SIGINT")
            .is_some()
            || Instant::now() >= hard_deadline
        {
            let _ = child.kill();
            let status = child.wait().expect("wait after productive-wait failure");
            let stderr = err_buf.lock().unwrap().clone();
            panic!("no completed mock requests before SIGINT: {status:?}\nstderr:\n{stderr}");
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    tokio::time::sleep(Duration::from_millis(250)).await;
    let signal_at = Instant::now();
    send_shutdown(&child, false, Shutdown::Interrupt);
    let status = loop {
        match child.try_wait().expect("try_wait after SIGINT") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    };
    assert!(
        signal_at.elapsed() < Duration::from_secs(3),
        "cancellation exceeded 3 s: {:?}",
        signal_at.elapsed()
    );
    let artifacts = ArtifactReader {
        dir: h.artifact_dir.path().to_path_buf(),
    };
    assert!(artifacts.was_cancelled(), "report:\n{}", artifacts.json());
    assert_spawn_closed_stdout_terminal(err_thread, err_buf, status, &h, 0);
}

/// Success path: a completed run whose stdout read end was
/// closed before spawn must still deliver its terminal classification —
/// the run-completed status echo rides the quiet emitter, so the run
/// exits 0 and publishes ownership instead of the reader thread
/// panicking before the terminal send.
#[cfg(unix)]
#[tokio::test]
async fn test_success_with_spawn_closed_stdout_publishes_ownership() {
    let h = AIPerfHarness::new().await;
    let (mut child, err_buf, err_thread) = spawn_profile_with_closed_stdout(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --request-count 2 --concurrency 1 --random-seed 42 --osl 100 \
             --ui none",
            h.mock.url
        ),
    );

    let hard_deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        match child.try_wait().expect("try_wait on completion") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    };
    assert_spawn_closed_stdout_terminal(err_thread, err_buf, status, &h, 0);
}

/// With stderr closed at spawn, the owner's post-drain all-failed
/// ERROR uses the error-swallowing bounded sink. The closed sink must not
/// change exit 1, the persisted report, or artifact ownership publication.
#[cfg(unix)]
#[tokio::test]
async fn failed_run_with_spawn_closed_stderr_preserves_classification_and_ownership() {
    // Every request fails post-send (100% injected 503s): the run reaches
    // the failed terminal with the reader thread live.
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        error_rate: 100.0,
        error_status_codes: vec![503],
        ..MockServerConfig::default()
    })
    .await;
    let (mut child, out_buf, out_thread) = spawn_profile_with_closed_stderr(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 8 --concurrency 2 --workers-max 1 \
             --random-seed 7 --ui none --export-level raw",
            h.mock.url
        ),
    );

    let hard_deadline = Instant::now() + Duration::from_secs(120);
    let status = loop {
        match child.try_wait().expect("try_wait on failed run") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    };
    out_thread.join().ok();
    let stdout = Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 1,
        "the owner's terminal ERROR must tolerate spawn-closed stderr \
         without changing the execution-stage failure classification\nstdout:\n{stdout}"
    );
    assert!(
        stdout.contains(RUN_STARTED),
        "the reader thread echoed run start before the failed terminal\nstdout:\n{stdout}"
    );
    assert!(
        stdout
            .contains("All 8 inference request(s) failed; no successful responses were collected."),
        "the failed run retains the oracle-aligned ERROR record on stdout \
         despite closed stderr\nstdout:\n{stdout}"
    );
    // A panic hook's stderr text is unobservable through this closed pipe.
    // Assert the authoritative exit classification and persisted artifacts
    // instead of relying on a vacuous absence-of-panic-text check.
    let artifacts = ArtifactReader {
        dir: h.artifact_dir.path().to_path_buf(),
    };
    assert!(
        artifacts
            .dir
            .join(".aiperf_artifact_ownership.json")
            .is_file(),
        "artifact ownership publication must survive the spawn-closed stderr"
    );
    assert!(
        artifacts.dir.join("aiperf-v2.json").is_file(),
        "missing aiperf-v2.json"
    );
    // An all-failed run suppresses the oracle v1 summary export by design
    // (the zero-success export guard), so the authoritative tallies come from
    // the committed native-v2 report, never the oracle-v1 profile_export_aiperf.json.
    let report = artifacts.native_json();
    assert_eq!(
        report
            .pointer("/metrics/error_request_count/series/0/stats/total")
            .and_then(serde_json::Value::as_f64),
        Some(8.0),
        "all eight requests recorded as errors: {report}"
    );
    assert_eq!(
        report["summary"]["was_cancelled"].as_bool(),
        Some(false),
        "the failed run must not be recorded as cancelled: {report}"
    );
    // The terminal's diagnostics survive publication — content, not just
    // counts: the persisted native-v2 record carries the per-cause
    // breakdown attributing all eight failures to the injected 503s. (The
    // code-prefixed terminal error text rides the stderr echo, pinned at
    // the unit level; aiperf-v2.json stores the causes.)
    let native = artifacts.native_json();
    let errors = native["errors"].as_array().cloned().unwrap_or_default();
    assert!(
        !errors.is_empty(),
        "aiperf-v2.json carries no errors: {native}"
    );
    let attributed: f64 = errors
        .iter()
        .filter_map(|entry| entry["count"].as_f64())
        .sum();
    assert_eq!(
        attributed, 8.0,
        "every failed request attributed in the persisted record: {errors:?}"
    );
    let messages = errors
        .iter()
        .filter_map(|entry| entry["message"].as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(
        messages.contains("503"),
        "the injected status surfaces in the persisted diagnostics: {messages}"
    );
}

/// A run with stderr closed at spawn survives the cancel/drain path:
/// cancelled classification, ownership publication, and native-v2 records
/// remain intact after double SIGINT. Oracle parity removes native-only
/// cancel/drain notices; this pin covers process and artifact survival.
#[cfg(unix)]
#[tokio::test]
async fn cancelled_run_with_spawn_closed_stderr_preserves_classification_and_ownership() {
    let h = AIPerfHarness::new().await;
    let completed = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_TOTAL
        .with_label_values(&["/v1/chat/completions", "POST", "200"]);
    let completed_before_spawn = completed.get();
    let (mut child, out_buf, out_thread) = spawn_profile_with_closed_stderr(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 20 --concurrency 5 --random-seed 42 --osl 100 \
             --ui simple",
            h.mock.url
        ),
    );

    let hard_deadline = Instant::now() + Duration::from_secs(120);
    let completed_target = completed_before_spawn.saturating_add(3);
    while completed.get() < completed_target {
        if child
            .try_wait()
            .expect("try_wait before productive SIGINT")
            .is_some()
            || Instant::now() >= hard_deadline
        {
            let _ = child.kill();
            let status = child.wait().expect("wait after productive-wait failure");
            let stdout = out_buf.lock().unwrap().clone();
            panic!("no completed mock requests before SIGINT: {status:?}\nstdout:\n{stdout}");
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }

    // First SIGINT fires the Cancelling… notice; the second forces the
    // skip-drain notice. Both hit the closed stderr.
    send_shutdown(&child, false, Shutdown::Interrupt);
    tokio::time::sleep(Duration::from_millis(250)).await;
    send_shutdown(&child, false, Shutdown::Interrupt);
    let status = loop {
        match child.try_wait().expect("try_wait after SIGINT") {
            Some(s) => break s,
            None => {
                if Instant::now() >= hard_deadline {
                    let _ = child.kill();
                    break child.wait().expect("wait after SIGKILL");
                }
                tokio::time::sleep(Duration::from_millis(50)).await;
            }
        }
    };
    out_thread.join().ok();
    let stdout = Arc::try_unwrap(out_buf)
        .map(|m| m.into_inner().unwrap())
        .unwrap_or_default();
    let exit_code = status.code().unwrap_or(-1);
    assert_eq!(
        exit_code, 0,
        "the cancelled classification must survive a spawn-closed stderr \
         (101 would mean the cancel notice panicked the cancel-writer \
         thread — its dropped result sender cascades to Err, and main's \
         error print hits the same closed pipe; the drain notice runs on \
         the unjoined signal-waiter thread, whose panic this pin cannot \
         observe)\nstdout:\n{stdout}"
    );
    assert!(
        stdout.contains(RUN_STARTED),
        "the reader thread echoed run start\nstdout:\n{stdout}"
    );
    let artifacts = ArtifactReader {
        dir: h.artifact_dir.path().to_path_buf(),
    };
    assert!(artifacts.was_cancelled(), "report:\n{}", artifacts.json());
    assert!(
        artifacts
            .dir
            .join(".aiperf_artifact_ownership.json")
            .is_file(),
        "artifact ownership publication must survive the spawn-closed stderr"
    );
    assert!(
        artifacts.dir.join("aiperf-v2.json").is_file(),
        "missing aiperf-v2.json"
    );
}

/// A Ctrl+C during the second native trial must reach that trial's typed
/// cancellation channel rather than a stale signal waiter from the first.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_during_second_trial_cancels_gracefully() {
    let h = AIPerfHarness::new().await;
    let mut r = run_with_sigint(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 5 --num-profile-runs 3 --concurrency 5 --random-seed 42 \
             --osl 100 --workers-max 1 --ui simple",
            h.mock.url
        ),
        Duration::from_millis(500),
        2,
        3,
        false,
    );

    assert_eq!(r.stdout.matches(RUN_STARTED).count(), 2);
    assert!(!r.artifacts.dir.join("profile_runs/run_0003").exists());
    r.artifacts.dir = r.artifacts.dir.join("profile_runs/run_0002");
    assert_partial_results(&r, 130);
}

/// A terminal Ctrl-C signals the parent's foreground group. Its forwarded
/// signal can cancel the isolated execution child before the typed cancel
/// frame arrives. The parent must accept that cancelled terminal rather than
/// report a protocol failure for the unanswered control.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_to_process_group_cancels_gracefully() {
    let h = AIPerfHarness::new().await;
    let r = run_with_sigint(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat --streaming \
             --benchmark-duration 20 --concurrency 5 --random-seed 42 --osl 100 \
             --workers-max 4 --ui simple",
            h.mock.url
        ),
        Duration::from_millis(250),
        1,
        3,
        true,
    );

    assert_eq!(
        r.exit_code, 0,
        "process-group SIGINT should exit with the single-run reporting status\nstdout:\n{}\nstderr:\n{}",
        r.stdout, r.stderr
    );
    assert!(
        !r.output()
            .contains("before the interrupt cancel control_result"),
        "an unanswered cancel control must not become a protocol failure\n{}",
        r.output()
    );
    assert!(
        r.artifacts.was_cancelled(),
        "was_cancelled flag should be True after process-group Ctrl+C; exit_code={}\nstdout:\n{}\nstderr:\n{}",
        r.exit_code,
        r.stdout,
        r.stderr
    );
}

/// Interrupt a deliberately enormous corpus before any inference admission.
/// Startup and post-signal budgets are separate so a loaded host cannot spend
/// the cancellation deadline acquiring the tokenizer or starting the child.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_during_dataset_build_exits_boundedly() {
    let h = AIPerfHarness::new().await;
    let capture = tempfile::tempdir().unwrap();
    let stdout_path = capture.path().join("stdout");
    let stderr_path = capture.path().join("stderr");
    let mut child = Command::new(exec_binary())
        .args([
            "profile",
            "--model",
            "mock",
            "--url",
            &h.mock.url,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--tokenizer",
            "builtin",
            "--request-count",
            "50000000",
            "--warmup-request-count",
            "1",
            "--ui",
            "simple",
            // The build-start marker is a DEBUG event; the default console
            // carries only the oracle's post-build dataset summary.
            "--log-level",
            "debug",
            "--artifact-dir",
            h.artifact_dir.path().to_str().unwrap(),
        ])
        .stdin(Stdio::null())
        .stdout(std::fs::File::create(&stdout_path).unwrap())
        .stderr(std::fs::File::create(&stderr_path).unwrap())
        .spawn()
        .unwrap();
    let output = || {
        format!(
            "{}\n{}",
            std::fs::read_to_string(&stdout_path).unwrap(),
            std::fs::read_to_string(&stderr_path).unwrap()
        )
    };
    let startup_deadline = Instant::now() + Duration::from_secs(120);
    loop {
        if output().contains("Building synthetic dataset") {
            break;
        }
        if child.try_wait().unwrap().is_some() || Instant::now() >= startup_deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("dataset build did not start: {}", output());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(!output().contains("Phase warmup started"), "{}", output());
    send_shutdown(&child, false, Shutdown::Interrupt);
    let cancel_deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= cancel_deadline {
            // The execution child owns a separate process group; reap it too
            // on a regression, rather than leaking the huge corpus build.
            #[cfg(target_os = "linux")]
            if let Ok(children) = std::fs::read_to_string(format!(
                "/proc/{}/task/{}/children",
                child.id(),
                child.id()
            )) {
                for pid in children
                    .split_whitespace()
                    .filter_map(|pid| pid.parse::<i32>().ok())
                {
                    let _ = nix::sys::signal::kill(
                        nix::unistd::Pid::from_raw(pid),
                        nix::sys::signal::Signal::SIGKILL,
                    );
                }
            }
            let _ = child.kill();
            let _ = child.wait();
            panic!(
                "single SIGINT failed to stop dataset build within 30 seconds: {}",
                output()
            );
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    let text = output();
    // The oracle's no-results shutdown guard exits 1 when no profiling
    // record exists, including a cancel before inference admission.
    assert_eq!(status.code(), Some(1), "{text}");
    assert!(text.contains("No profile results to export"), "{text}");
    assert!(text.contains("Log File:"), "{text}");
    assert!(!text.contains("Phase warmup started"), "{text}");
    assert_eq!(
        text.matches("Cancelling… (press Ctrl-C again to skip drain)")
            .count(),
        0,
        "{text}"
    );
    assert!(!text.contains("Skipping drain"), "{text}");
    assert!(
        !h.artifact_dir
            .path()
            .join(".aiperf_artifact_ownership.json")
            .exists(),
        "unbuilt dataset must not publish report ownership: {text}"
    );
    for entry in std::fs::read_dir(h.artifact_dir.path()).unwrap() {
        let name = entry.unwrap().file_name();
        let name = name.to_string_lossy();
        assert!(
            !name.starts_with(".shard-") && !name.ends_with(".tmp"),
            "stranded {name}"
        );
    }
    for name in [
        "inputs.json",
        "aiperf-v2.json",
        ".aiperf_results_ready.json",
    ] {
        assert!(
            !h.artifact_dir.path().join(name).exists(),
            "unbuilt dataset published {name}"
        );
    }
}

/// A distributed run cancelled mid-profiling still writes its
/// controller-owned phase bundle from what actually ran: both started phases
/// present with the whole-run cancellation latch carried into every manifest
/// entry — no placeholder for anything unstarted, no fake completed window.
#[cfg(unix)]
#[tokio::test]
async fn test_distributed_ctrl_c_phase_bundle_carries_cancellation() {
    let h = AIPerfHarness::new_with(tuned_mock_config(600.0, 5.0)).await;
    let config = h.artifact_path().join("bench-distributed-cancel.yaml");
    std::fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             randomSeed: 7\n\
             benchmark:\n\
            \x20 model: {DEFAULT_MODEL}\n\
            \x20 endpoint:\n\
            \x20   url: {}/v1/chat/completions\n\
            \x20   type: chat\n\
            \x20   streaming: true\n\
            \x20 dataset:\n\
            \x20   type: synthetic\n\
            \x20   entries: 4\n\
            \x20   prompts: {{isl: 64, osl: 4}}\n\
            \x20 gpu_telemetry: {{enabled: false}}\n\
            \x20 server_metrics: {{enabled: false}}\n\
            \x20 phases:\n\
            \x20 - name: warmup\n\
            \x20   type: concurrency\n\
            \x20   concurrency: 1\n\
            \x20   requests: 1\n\
            \x20 - name: profiling\n\
            \x20   type: constant\n\
            \x20   duration: 30\n\
            \x20   rate: 10\n\
            \x20   concurrency: 2\n\
            \x20 - name: burst\n\
            \x20   kind: profiling\n\
            \x20   type: concurrency\n\
            \x20   concurrency: 1\n\
            \x20   requests: 2\n\
             \n\
             runtime:\n\
            \x20 worker_groups: 2\n\
            \x20 ui: none\n",
            h.mock.url
        ),
    )
    .expect("write config");
    let r = run_with_shutdown_gate(
        &h,
        &format!("--config {} --export-level raw --ui none", config.display()),
        Duration::from_millis(300),
        1,
        4,
        false,
        Shutdown::Interrupt,
        false,
        None,
        &[],
    );
    assert!(
        r.artifacts.was_cancelled(),
        "the run is cancelled: report:\n{}",
        r.artifacts.json()
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(h.artifact_path().join("phase_manifest.json"))
            .expect("both phases started, so the controller-owned bundle exists"),
    )
    .expect("manifest parses");
    let phases = manifest["phases"].as_array().expect("phases");
    assert_eq!(
        phases.len(),
        2,
        "only the started phases; burst never started: {manifest}"
    );
    assert_eq!(phases[0]["phase_name"], "warmup");
    assert_eq!(phases[1]["phase_name"], "profiling");
    assert!(
        phases.iter().all(|phase| phase["phase_name"] != "burst"),
        "no placeholder entry for the never-started phase: {manifest}"
    );
    assert!(
        !h.artifact_path().join("phases/burst").exists(),
        "no artifact directory for the never-started phase"
    );
    assert_eq!(
        r.exit_code, 0,
        "SIGINT terminal disposition: stdout:{} stderr:{}",
        r.stdout, r.stderr
    );
    for phase in phases {
        assert_eq!(
            phase["was_cancelled"],
            serde_json::json!(true),
            "the whole-run latch marks every returned snapshot: {phase}"
        );
    }
}

/// PIDs whose parent is `pid`, across every thread of that process.
///
/// The execution child is spawned from whichever thread runs the native
/// supervisor, so reading only the main thread's `/proc` children file can
/// miss it.
#[cfg(target_os = "linux")]
fn child_pids_of(pid: u32) -> Vec<i32> {
    let mut pids = Vec::new();
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return pids;
    };
    for task in tasks.flatten() {
        let Ok(children) = std::fs::read_to_string(task.path().join("children")) else {
            continue;
        };
        pids.extend(
            children
                .split_whitespace()
                .filter_map(|child| child.parse::<i32>().ok()),
        );
    }
    pids
}

/// A distributed controller cancelled before it dispatches any work leaves no
/// profiling record and no summary, so the public parent exits the oracle's
/// reporting failure (1), not the forwarded signal's 130.
///
/// Two pre-dispatch windows are covered. `execution-child` signals as soon as
/// the execution child exists, before it has read the request, so the direct
/// cancellation envelope is the one that answers. `tokenizer-loading` signals
/// during the controller's own corpus preparation (the tokenizer load takes
/// seconds here), so the controller's pre-dispatch check answers. Both must
/// exit 1; the absence of the phase-start line proves no dispatch happened.
#[cfg(all(target_os = "linux", unix))]
#[tokio::test]
async fn test_distributed_ctrl_c_before_dispatch_exits_no_results() {
    for gate in ["execution-child", "tokenizer-loading"] {
        let h = AIPerfHarness::new().await;
        let capture = tempfile::tempdir().unwrap();
        let stdout_path = capture.path().join("stdout");
        let stderr_path = capture.path().join("stderr");
        let config = h.artifact_path().join("bench-distributed-predispatch.yaml");
        std::fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\n\
                 randomSeed: 7\n\
                 benchmark:\n\
                \x20 model: {DEFAULT_MODEL}\n\
                \x20 endpoint:\n\
                \x20   url: {}/v1/chat/completions\n\
                \x20   type: chat\n\
                \x20   streaming: true\n\
                \x20 dataset:\n\
                \x20   type: synthetic\n\
                \x20   entries: 2000\n\
                \x20   prompts: {{isl: 64, osl: 4}}\n\
                \x20 gpu_telemetry: {{enabled: false}}\n\
                \x20 server_metrics: {{enabled: false}}\n\
                \x20 phases:\n\
                \x20 - name: profiling\n\
                \x20   type: constant\n\
                \x20   duration: 30\n\
                \x20   rate: 10\n\
                \x20   concurrency: 2\n\
                 \n\
                 runtime:\n\
                \x20 worker_groups: 2\n\
                \x20 ui: none\n",
                h.mock.url
            ),
        )
        .expect("write config");
        let tokenizer = default_tokenizer();
        let mut child = Command::new(exec_binary())
            .args([
                "profile",
                "--config",
                config.to_str().unwrap(),
                "--ui",
                "none",
                "--log-level",
                "info",
                "--artifact-dir",
                h.artifact_dir.path().to_str().unwrap(),
                "--tokenizer",
                tokenizer.as_str(),
            ])
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("PYTHONUNBUFFERED", "1")
            .env("MALLOC_ARENA_MAX", "2")
            .stdin(Stdio::null())
            .stdout(std::fs::File::create(&stdout_path).unwrap())
            .stderr(std::fs::File::create(&stderr_path).unwrap())
            .spawn()
            .unwrap_or_else(|error| panic!("failed to spawn `{}`: {error}", exec_binary()));
        let output = || {
            format!(
                "{}\n{}",
                std::fs::read_to_string(&stdout_path).unwrap_or_default(),
                std::fs::read_to_string(&stderr_path).unwrap_or_default()
            )
        };
        let startup_deadline = Instant::now() + Duration::from_secs(120);
        loop {
            let ready = match gate {
                "execution-child" => !child_pids_of(child.id()).is_empty(),
                _ => output().contains("Configuring tokenizer(s) for native dataset preparation"),
            };
            if ready {
                break;
            }
            if child.try_wait().unwrap().is_some() {
                panic!(
                    "profile exited before the {gate} pre-dispatch gate: {}",
                    output()
                );
            }
            if Instant::now() >= startup_deadline {
                let _ = child.kill();
                let _ = child.wait();
                panic!("{gate} pre-dispatch gate never reached: {}", output());
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        send_shutdown(&child, false, Shutdown::Interrupt);
        let cancel_deadline = Instant::now() + Duration::from_secs(60);
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= cancel_deadline {
                for pid in child_pids_of(child.id()) {
                    let _ = nix::sys::signal::kill(
                        nix::unistd::Pid::from_raw(pid),
                        nix::sys::signal::Signal::SIGKILL,
                    );
                }
                let _ = child.kill();
                let _ = child.wait();
                panic!(
                    "single SIGINT failed to stop the {gate} pre-dispatch controller within \
                     60 seconds: {}",
                    output()
                );
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let text = output();
        assert_eq!(
            status.code(),
            Some(1),
            "gate={gate}: a pre-dispatch cancel has no profiling record, so the parent exits \
             the reporting failure's 1, not the forwarded signal's 130: {text}"
        );
        assert!(text.contains("No profile results to export"), "{text}");
        assert!(
            !text.contains(RUN_STARTED),
            "gate={gate}: no worker group may have started: {text}"
        );
        assert!(
            !h.artifact_dir.path().join("aiperf-v2.json").exists(),
            "gate={gate}: an undispatched run must not publish a report: {text}"
        );
    }
}

/// The oracle-parity cancellation/drain witness — a mid-run Ctrl+C
/// on a request-count run with completed traffic exits 0 inside the budget
/// (the oracle's single-run controller exports the partial report and exits
/// its shutdown-reporting outcome), writes the partial export with
/// `was_cancelled`, and leaves no record for abandoned in-flight requests
/// (executed against the pinned oracle in the probe series: oracle
/// cancels in ~1s, exports partials, and abandons in-flight work the same
/// way).
///
/// The signal is causally gated on the mock observing BOTH four completed
/// responses AND at least two in-flight requests, so the abandoned-work
/// assertions below are proven against a live in-flight population, not a
/// timing guess.
#[cfg(unix)]
#[tokio::test]
async fn test_ctrl_c_request_count_partial_export_oracle_parity() {
    let h = AIPerfHarness::new_with(tuned_mock_config(100.0, 10.0)).await;
    let in_progress = h
        .mock
        .state
        .recorder
        .metrics
        .aiperf
        .REQUESTS_IN_PROGRESS
        .with_label_values(&["/v1/chat/completions"]);
    let r = run_with_shutdown_gate_when(
        &h,
        &format!(
            "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
             --request-count 200 --concurrency 4 --osl 8 --ui none",
            h.mock.url
        ),
        // No post-gate delay: the gauge re-polls on a 1 ms loop right up to
        // the signal, so the in-flight population is established at SIGINT.
        Duration::ZERO,
        1,
        4,
        false,
        Shutdown::Interrupt,
        false,
        None,
        &[],
        || in_progress.get() >= 2,
    );
    assert_partial_results(&r, 0);
    let report = r.artifacts.json();
    let records = r.artifacts.jsonl();
    assert!(
        !records.is_empty() && records.len() < 200,
        "the export must be partial (0 < {} < 200)",
        records.len()
    );
    for record in &records {
        assert!(
            record.get("error").is_none_or(serde_json::Value::is_null),
            "an abandoned in-flight request left an error record: {record}"
        );
    }
    assert!(
        report["error_request_count"].is_null(),
        "abandoned in-flight requests must not count as errors: {report}"
    );
}
