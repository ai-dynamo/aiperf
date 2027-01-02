// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Failure-path coverage for the operator-side admission validators.
//!
//! [`job_validator::validate_admitted_job`] and
//! [`sweep_validator::validate_admitted_sweep`] run the installed native
//! binary's private `--kube-validate-job` / `--kube-validate-sweep` roles
//! through `run_bounded_native_role`. The accept and reject paths are covered
//! at the role boundary in
//! `kube_native_surface` in the `aiperf` integration suite; the three
//! transport-shaped outcomes the *operator* must map — a child that cannot be
//! started, a response that violates the byte bound, and a deadline that
//! expires — are exercised here against real unix fixture processes, because
//! the mapping (and its error variant) is the operator's, not the role's.
//!
//! The timeout fixtures are driven by the injected `SimClock`: the test
//! advances virtual time past the role's budget instead of sleeping for the
//! timeout. Short real sleeps only settle bounded ETXTBSY retries first.

use std::future::Future;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use aiperf_kube::operator::engine::clock::EngineClock;
use aiperf_kube::operator::engine::native_role::{
    SWEEP_MATERIALIZATION_SCHEMA_VERSION, sweep_request_digest,
};
use aiperf_kube::operator::http::job_validator::{JobValidationError, validate_admitted_job};
use aiperf_kube::operator::http::sweep_validator::{SweepValidationError, validate_admitted_sweep};
use serde_json::{Value, json};

/// A simulated clock at a fixed epoch, for the deadline fixtures.
fn sim_clock() -> (Rc<aiperf_core::clock::SimClock>, EngineClock) {
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock = EngineClock::simulated(sim.clone(), 0).expect("sim clock anchors");
    (sim, clock)
}

/// Let parked tasks observe the latest clock advance.
async fn settle() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

/// Retry only a transient exec-busy refusal from a concurrent harness fork.
///
/// A fork can briefly hold the script's staging write descriptor before exec,
/// causing ETXTBSY even though the writer has closed it in this thread. Twenty
/// 25 ms real-time retries absorb that test-only race. Every other spawn cause
/// returns immediately; production retry policy is unchanged.
const EXECUTABLE_FILE_BUSY_RETRIES: usize = 20;
const EXECUTABLE_FILE_BUSY_RETRY_DELAY: Duration = Duration::from_millis(25);
/// Exceeds the full 500 ms retry budget before the hung fixture advances time.
const HUNG_ROLE_RETRY_SETTLE: Duration = Duration::from_millis(600);

async fn with_executable_file_busy_retry<E, F, Fut, B>(
    mut call: F,
    is_executable_file_busy: B,
) -> Result<(), E>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<(), E>>,
    B: Fn(&E) -> bool,
{
    let mut retries = 0;
    loop {
        let result = call().await;
        let should_retry = match &result {
            Ok(()) => false,
            Err(error) => is_executable_file_busy(error),
        };
        if !should_retry || retries == EXECUTABLE_FILE_BUSY_RETRIES {
            return result;
        }
        retries += 1;
        tokio::time::sleep(EXECUTABLE_FILE_BUSY_RETRY_DELAY).await;
    }
}

/// Match only the shared runner's spawn-error prefix and its closed OS class.
/// Nonzero-child diagnostics use the same Transport variant but a different
/// prefix, so stderr containing these strings can never trigger a retry.
fn is_spawn_executable_file_busy(message: &str, spawn_prefix: &str) -> bool {
    let Some(cause) = message.strip_prefix(spawn_prefix) else {
        return false;
    };
    matches!(
        cause,
        "ExecutableFileBusy" | "ExecutableFileBusy (os error 26)"
    ) || cause.ends_with("(os error 26)")
}

fn is_job_executable_file_busy(error: &JobValidationError) -> bool {
    matches!(error, JobValidationError::Transport(message)
        if is_spawn_executable_file_busy(message, "could not start native AIPerfJob validator: "))
}

fn is_sweep_executable_file_busy(error: &SweepValidationError) -> bool {
    matches!(error, SweepValidationError::Transport(message)
        if is_spawn_executable_file_busy(message, "could not start native AIPerfSweep validator: "))
}

/// Write an executable `/bin/sh` fixture.
fn script(directory: &Path, name: &str, body: &str) -> PathBuf {
    let path = directory.join(name);
    std::fs::write(&path, body).expect("write fixture script");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
        .expect("make fixture executable");
    path
}

/// Count real script executions, excluding every spawn attempt that failed
/// before the kernel started the child.
fn execution_count(binary: &Path) -> usize {
    let log = binary.with_extension("executions");
    match std::fs::read(log) {
        Ok(contents) => contents.iter().filter(|byte| **byte == b'\n').count(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
        Err(error) => panic!("read fixture execution log: {error}"),
    }
}

/// An admitted CR with a valid identity binding and no spec content: the
/// validators forward the projected request to the role and never open
/// `spec`, so the failure paths need nothing more than a well-formed identity.
fn admitted(kind: &str) -> Value {
    json!({
        "apiVersion": "aiperf.nvidia.com/v1alpha1",
        "kind": kind,
        "metadata": {
            "name": "bench",
            "namespace": "bench-ns",
            "uid": "uid-1",
            "generation": 1,
            "creationTimestamp": "2026-01-01T00:00:00Z",
        },
        "spec": {},
    })
}

/// A child that cannot be started is a transport failure, never a rejection:
/// the validator reports an infrastructure failure that the admission dispatch
/// resolves through the configured `failurePolicy` (`Ignore` admits, `Fail`
/// denies) rather than denying outright.
#[tokio::test(flavor = "current_thread")]
async fn a_child_that_cannot_be_started_is_a_transport_error() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_, clock) = sim_clock();
            let missing = Path::new("/nonexistent/aiperf-native-role");

            let job_body = admitted("AIPerfJob");
            let mut job_attempts = 0;
            let job = with_executable_file_busy_retry(
                || {
                    job_attempts += 1;
                    validate_admitted_job(&job_body, &clock, Some(missing), 30.0)
                },
                is_job_executable_file_busy,
            )
            .await
            .expect_err("a missing binary cannot be started");
            assert!(
                matches!(&job, JobValidationError::Transport(message)
                    if message.contains("native AIPerfJob validator")
                        && message.contains("NotFound")
                        && !message.contains("/nonexistent")),
                "a spawn failure is a sanitized transport error naming the role: {job:?}"
            );
            assert_eq!(job_attempts, 1, "ENOENT must not be retried");

            let sweep_body = admitted("AIPerfSweep");
            let mut sweep_attempts = 0;
            let sweep = with_executable_file_busy_retry(
                || {
                    sweep_attempts += 1;
                    validate_admitted_sweep(&sweep_body, &clock, Some(missing), 30.0)
                },
                is_sweep_executable_file_busy,
            )
            .await
            .expect_err("a missing binary cannot be started");
            assert!(
                matches!(&sweep, SweepValidationError::Transport(message)
                    if message.contains("native AIPerfSweep validator")
                        && message.contains("NotFound")
                        && !message.contains("/nonexistent")),
                "a spawn failure is a sanitized transport error naming the role: {sweep:?}"
            );
            assert_eq!(sweep_attempts, 1, "ENOENT must not be retried");

            let mut busy_attempts = 0;
            let started = with_executable_file_busy_retry(
                || {
                    busy_attempts += 1;
                    let result = match busy_attempts {
                        1 => Err(SweepValidationError::Transport(
                            "could not start native AIPerfSweep validator: ExecutableFileBusy".to_owned(),
                        )),
                        2 => Err(SweepValidationError::Transport(
                            "could not start native AIPerfSweep validator: Uncategorized (os error 26)"
                                .to_owned(),
                        )),
                        _ => Ok(()),
                    };
                    async move { result }
                },
                is_sweep_executable_file_busy,
            )
            .await;
            assert!(started.is_ok(), "a transient ETXTBSY clears on retry");
            assert_eq!(busy_attempts, 3);

            let mut persistent_attempts = 0;
            let persistent = with_executable_file_busy_retry(
                || {
                    persistent_attempts += 1;
                    async move {
                        Err(SweepValidationError::Transport(
                            "could not start native AIPerfSweep validator: ExecutableFileBusy (os error 26)"
                                .to_owned(),
                        ))
                    }
                },
                is_sweep_executable_file_busy,
            )
            .await
            .expect_err("a persistent ETXTBSY remains a failure");
            assert!(is_sweep_executable_file_busy(&persistent));
            assert_eq!(
                persistent_attempts,
                EXECUTABLE_FILE_BUSY_RETRIES + 1,
                "busy retries are bounded"
            );
        })
        .await;
}

/// A response past the role's byte bound is a protocol violation, not a
/// retryable transport failure: the role broke its own output contract.
#[tokio::test(flavor = "current_thread")]
async fn a_response_past_the_byte_bound_is_a_protocol_error() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_, clock) = sim_clock();
            let directory = tempfile::tempdir().expect("fixture directory");
            // 128 KiB, twice the 64 KiB stdout bound.
            let binary = script(
                directory.path(),
                "oversized",
                "#!/bin/sh\nhead -c 131072 /dev/zero\n",
            );

            let job_body = admitted("AIPerfJob");
            let job = with_executable_file_busy_retry(
                || validate_admitted_job(&job_body, &clock, Some(&binary), 30.0),
                is_job_executable_file_busy,
            )
            .await
            .expect_err("a response past the byte bound is a protocol violation");
            assert!(
                matches!(&job, JobValidationError::Protocol(message)
                    if message.contains("exceeded its byte limit")),
                "an oversized job response is a protocol error: {job:?}"
            );

            let sweep_body = admitted("AIPerfSweep");
            let sweep = with_executable_file_busy_retry(
                || validate_admitted_sweep(&sweep_body, &clock, Some(&binary), 30.0),
                is_sweep_executable_file_busy,
            )
            .await
            .expect_err("a response past the byte bound is a protocol violation");
            assert!(
                matches!(&sweep, SweepValidationError::Protocol(message)
                    if message.contains("exceeded its byte limit")),
                "an oversized sweep response is a protocol error: {sweep:?}"
            );
        })
        .await;
}

/// A hung role is ended by its own deadline, mapped to a transport failure —
/// the operator retries rather than denying the admission.
#[tokio::test(flavor = "current_thread")]
async fn a_hung_role_is_ended_by_its_deadline() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let directory = tempfile::tempdir().expect("fixture directory");
            // `exec` replaces the shell, so the SIGTERM/SIGKILL reaches the
            // blocking process itself rather than an intermediate shell.
            let binary = script(directory.path(), "hang", "#!/bin/sh\nexec sleep 600\n");

            // Job validator: advance virtual time past the 30 s budget.
            let (sim, clock) = sim_clock();
            let body = admitted("AIPerfJob");
            let call = {
                let clock = clock.clone();
                let binary = binary.clone();
                tokio::task::spawn_local(async move {
                    with_executable_file_busy_retry(
                        || validate_admitted_job(&body, &clock, Some(&binary), 30.0),
                        is_job_executable_file_busy,
                    )
                    .await
                })
            };
            settle().await;
            // Finish any real-time ETXTBSY retries before advancing SimClock.
            tokio::time::sleep(HUNG_ROLE_RETRY_SETTLE).await;
            sim.advance_to(30_000_000_000);
            settle().await;
            let job = call.await.expect("validator task").expect_err("times out");
            assert!(
                matches!(&job, JobValidationError::Transport(message)
                    if message.contains("timed out")),
                "the deadline is a transport failure: {job:?}"
            );

            // Sweep validator: a fresh clock, same budget.
            let (sim, clock) = sim_clock();
            let body = admitted("AIPerfSweep");
            let call = {
                let clock = clock.clone();
                let binary = binary.clone();
                tokio::task::spawn_local(async move {
                    with_executable_file_busy_retry(
                        || validate_admitted_sweep(&body, &clock, Some(&binary), 30.0),
                        is_sweep_executable_file_busy,
                    )
                    .await
                })
            };
            settle().await;
            // Finish any real-time ETXTBSY retries before advancing SimClock.
            tokio::time::sleep(HUNG_ROLE_RETRY_SETTLE).await;
            sim.advance_to(30_000_000_000);
            settle().await;
            let sweep = call.await.expect("validator task").expect_err("times out");
            assert!(
                matches!(&sweep, SweepValidationError::Transport(message)
                    if message.contains("timed out")),
                "the deadline is a transport failure: {sweep:?}"
            );
        })
        .await;
}

/// A nonzero validator child's stderr reaches the operator's rejection message,
/// so it is redacted at this boundary: a credential the child echoed must not
/// survive into the API response or the operator's logs. Removing the redactor
/// would leave the canary intact and this test red. Both job and sweep stderr
/// also carry spawn-like `os error 26` and `ExecutableFileBusy` text. A script
/// side-effect log counts actual child executions independently of spawn calls,
/// so a successful ETXTBSY retry cannot masquerade as a duplicate execution.
#[tokio::test(flavor = "current_thread")]
async fn a_failing_child_stderr_is_redacted_before_it_reaches_the_message() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_, clock) = sim_clock();
            let directory = tempfile::tempdir().expect("fixture directory");
            let binary = script(
                directory.path(),
                "leaky",
                "#!/bin/sh\n\
                 printf 'execution\\n' >> \"$0.executions\"\n\
                 echo 'fatal: request to https://user:synthetic-secret@host/v1?api_key=synthetic-secret failed: ExecutableFileBusy (os error 26)' >&2\n\
                 exit 1\n",
            );

            let job_body = admitted("AIPerfJob");
            let job = with_executable_file_busy_retry(
                || validate_admitted_job(&job_body, &clock, Some(&binary), 30.0),
                is_job_executable_file_busy,
            )
            .await
            .expect_err("a nonzero job child is a transport failure");
            let JobValidationError::Transport(job_message) = &job else {
                panic!("expected a job transport failure: {job:?}");
            };
            assert!(
                job_message.contains("exited with code 1"),
                "the job child actually spawned and exited: {job_message}"
            );
            assert!(
                job_message.contains("<redacted>"),
                "the job diagnostic must carry the redaction marker: {job_message}"
            );
            assert!(
                !job_message.contains("synthetic-secret"),
                "the job credential must not survive: {job_message}"
            );
            assert_eq!(
                execution_count(&binary),
                1,
                "the job child ran exactly once after any spawn-only retries"
            );

            let sweep_body = admitted("AIPerfSweep");
            let sweep = with_executable_file_busy_retry(
                || validate_admitted_sweep(&sweep_body, &clock, Some(&binary), 30.0),
                is_sweep_executable_file_busy,
            )
            .await
            .expect_err("a nonzero sweep child is a transport failure");
            let SweepValidationError::Transport(message) = &sweep else {
                panic!("expected a transport failure: {sweep:?}");
            };
            assert!(
                message.contains("exited with code 1"),
                "the sweep child actually spawned and exited: {message}"
            );
            assert!(
                message.contains("<redacted>"),
                "the diagnostic must carry the redaction marker: {message}"
            );
            assert!(
                !message.contains("synthetic-secret"),
                "the credential must not survive into the message: {message}"
            );
            assert_eq!(
                execution_count(&binary),
                2,
                "the sweep child ran exactly once after any spawn-only retries"
            );
        })
        .await;
}

/// Force a request write to need a reader rather than fit inside the pipe.
/// This is below the validators' 4 MiB input bound but above Linux's default
/// maximum pipe capacity, matching the native-role lifecycle controls.
fn admitted_past_pipe_capacity(kind: &str) -> Value {
    let mut body = admitted(kind);
    body["spec"]["fixturePadding"] = json!("x".repeat(2 * 1024 * 1024));
    body
}

/// Match the native roles' read-to-EOF lifecycle before emitting a response.
/// Capture stdin and the role argument so response tests also prove delivery.
fn consuming_script(directory: &Path, name: &str, response: &[u8]) -> PathBuf {
    std::fs::write(directory.join(format!("{name}.response")), response)
        .expect("write fixture response");
    script(
        directory,
        name,
        "#!/bin/sh\n\
         printf '%s' \"$1\" > \"$0.role\" || exit 70\n\
         cat > \"$0.request\" || exit 70\n\
         cat \"$0.response\" || exit 70\n",
    )
}

fn assert_received_request(binary: &Path, role: &str, body: &Value) {
    assert_eq!(
        std::fs::read(binary.with_extension("role")).expect("captured role argument"),
        role.as_bytes(),
    );
    let received = std::fs::read(binary.with_extension("request")).expect("captured request");
    let expected = serde_json::to_vec(body).expect("serialize expected request");
    // Do not print a multi-megabyte request on assertion failure.
    assert!(
        received == expected,
        "the child must receive the exact request"
    );
}

/// Exit 0 alone is not a verdict. The job role's success contract is exit 0 with
/// empty stdout, and the sweep role's is exit 0 plus an acknowledgement bound to
/// the request. Consume the request first, as the actual native roles do, so
/// response validation cannot race an early exit against the request write.
#[tokio::test(flavor = "current_thread")]
async fn exit_zero_with_an_unexpected_response_is_a_protocol_error() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_, clock) = sim_clock();
            let directory = tempfile::tempdir().expect("fixture directory");

            let garbage = consuming_script(directory.path(), "garbage", b"not an acknowledgement");
            let job_body = admitted_past_pipe_capacity("AIPerfJob");
            let job = with_executable_file_busy_retry(
                || validate_admitted_job(&job_body, &clock, Some(&garbage), 30.0),
                is_job_executable_file_busy,
            )
            .await
            .expect_err("garbage stdout with exit 0 is not a job verdict");
            assert_received_request(&garbage, "--kube-validate-job", &job_body);
            assert!(
                matches!(job, JobValidationError::Protocol(_)),
                "a job exit 0 with garbage stdout must be a protocol error: {job:?}"
            );

            let sweep_body = admitted_past_pipe_capacity("AIPerfSweep");
            for (name, response) in [
                ("garbage-sweep", b"not an acknowledgement".as_slice()),
                ("empty-sweep", b"".as_slice()),
                ("object-sweep", b"{}".as_slice()),
            ] {
                let binary = consuming_script(directory.path(), name, response);
                let sweep = with_executable_file_busy_retry(
                    || validate_admitted_sweep(&sweep_body, &clock, Some(&binary), 30.0),
                    is_sweep_executable_file_busy,
                )
                .await
                .expect_err("an exit 0 without a bound acknowledgement is not a sweep verdict");
                assert_received_request(&binary, "--kube-validate-sweep", &sweep_body);
                assert!(
                    matches!(sweep, SweepValidationError::Protocol(_)),
                    "{name}: a sweep exit 0 without a valid acknowledgement must be a protocol \
                     error: {sweep:?}"
                );
            }

            let silent = consuming_script(directory.path(), "silent", b"");
            with_executable_file_busy_retry(
                || validate_admitted_job(&job_body, &clock, Some(&silent), 30.0),
                is_job_executable_file_busy,
            )
            .await
            .expect("exit 0 with empty stdout is the job success contract");
            assert_received_request(&silent, "--kube-validate-job", &job_body);

            let request = serde_json::to_vec(&sweep_body).expect("serialize sweep request");
            let mut ack = json!({
                "schemaVersion": SWEEP_MATERIALIZATION_SCHEMA_VERSION,
                "sourceDigest": sweep_request_digest(&request),
                "sweepName": "bench",
                "sweepNamespace": "bench-ns",
                "sweepUid": "uid-1",
                "sweepGeneration": 1,
            });
            let bound = consuming_script(
                directory.path(),
                "bound-sweep",
                &serde_json::to_vec(&ack).expect("serialize bound acknowledgement"),
            );
            with_executable_file_busy_retry(
                || validate_admitted_sweep(&sweep_body, &clock, Some(&bound), 30.0),
                is_sweep_executable_file_busy,
            )
            .await
            .expect("exit 0 with a bound acknowledgement is the sweep success contract");
            assert_received_request(&bound, "--kube-validate-sweep", &sweep_body);

            ack["sourceDigest"] = json!(sweep_request_digest(b"another request"));
            let unbound = consuming_script(
                directory.path(),
                "unbound-sweep",
                &serde_json::to_vec(&ack).expect("serialize unbound acknowledgement"),
            );
            let error = with_executable_file_busy_retry(
                || validate_admitted_sweep(&sweep_body, &clock, Some(&unbound), 30.0),
                is_sweep_executable_file_busy,
            )
            .await
            .expect_err("a valid acknowledgement for another request is not a verdict");
            assert_received_request(&unbound, "--kube-validate-sweep", &sweep_body);
            assert!(
                matches!(&error, SweepValidationError::Protocol(message)
                    if message.contains("digest does not bind the request")),
                "a mismatched request digest must be a protocol error: {error:?}",
            );
        })
        .await;
}

/// A genuine broken pipe must not be hidden by the response-fixture repair.
/// The oversized request forces this child, which never reads stdin, to fail
/// delivery before its silent exit 0 can be interpreted as a job verdict.
#[tokio::test(flavor = "current_thread")]
async fn exit_zero_without_receiving_the_request_is_a_transport_error() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (_, clock) = sim_clock();
            let directory = tempfile::tempdir().expect("fixture directory");
            let binary = script(directory.path(), "unread", "#!/bin/sh\nexit 0\n");
            let job_body = admitted_past_pipe_capacity("AIPerfJob");
            let job = with_executable_file_busy_retry(
                || validate_admitted_job(&job_body, &clock, Some(&binary), 30.0),
                is_job_executable_file_busy,
            )
            .await
            .expect_err("a job request that was not delivered is not accepted");
            assert!(
                matches!(&job, JobValidationError::Transport(message)
                    if message.contains("without receiving its request")),
                "the job must preserve the request delivery failure: {job:?}",
            );

            let sweep_body = admitted_past_pipe_capacity("AIPerfSweep");
            let sweep = with_executable_file_busy_retry(
                || validate_admitted_sweep(&sweep_body, &clock, Some(&binary), 30.0),
                is_sweep_executable_file_busy,
            )
            .await
            .expect_err("a sweep request that was not delivered is not accepted");
            assert!(
                matches!(&sweep, SweepValidationError::Transport(message)
                    if message.contains("without receiving its request")),
                "the sweep must preserve the request delivery failure: {sweep:?}",
            );
        })
        .await;
}
