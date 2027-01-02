// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded subprocess plumbing for the private native Kubernetes roles.
//!
//! The port of the Python AIPerf operator's native role process. Every private
//! native role — the AIPerfJob materializer, the AIPerfSweep validator, the
//! eval materializer — is a short-lived child of the operator driven over
//! stdio: write one bounded request to stdin, read bounded stdout and stderr
//! under a deadline, and terminate the child on every failure path instead of
//! leaking it. This module owns that lifecycle once, so a caller supplies only
//! its role-specific argv, size bounds and exception mapping.
//!
//! # The deadline budgets the whole call
//!
//! `timeout_seconds` covers the request write, the bounded reads, the process
//! wait **and** the termination cleanup, all against one deadline computed at
//! entry. A hung or SIGTERM-ignoring child therefore cannot push the caller
//! past its own budget, plus at most `REAP_TIMEOUT` for the final post-SIGKILL
//! reap. The admission webhook depends on this: its apiserver-side
//! `timeoutSeconds` bounds the entire HTTP round trip, so the subprocess budget
//! has to leave real headroom.
//!
//! # The rejection report is owned elsewhere
//!
//! The closed, value-free rejection report a role writes to stdout on exit code
//! 2 is `aiperf_core::kubernetes_contracts::diagnostics`. This module parses it and
//! reuses those types rather than defining a parallel spelling — the Python
//! module's own comment says it mirrors that crate, and the CLI's private-role
//! host already consumes it.

use std::{path::Path, process::Stdio, time::Duration};

use crate::operator::engine::clock::EngineClock;
use aiperf_core::kubernetes_contracts::diagnostics::{MAX_DIAGNOSTICS, REJECTION_SCHEMA_VERSION};
use aiperf_core::model::exchange::diagnostics::{
    DiagnosticCode, MAX_PATH_LEN, RejectionDiagnostic,
};
use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
};

/// The marker the native side prints before aborting on a failed allocation.
///
/// The data cap stops allocations that earlier template fuel guards do not
/// reject first.
pub const ALLOCATION_FAILURE_MARKER: &[u8] = b"memory allocation of";

/// The longest a summarized rejection reason may be.
pub const MAX_REJECTION_REASON_LEN: usize = 512;

/// SIGTERM grace on a failure or cancellation path, capped by the role's own
/// remaining budget and never extending it.
const TERMINATE_GRACE: Duration = Duration::from_secs(5);

/// The post-SIGKILL reap bound, so cleanup can never outlive the caller's
/// deadline.
const REAP_TIMEOUT: Duration = Duration::from_secs(1);

/// The read chunk size, matching the Python's `64 * 1024`.
const READ_CHUNK: usize = 64 * 1024;

/// Bounded stdout, stderr and exit status from one private role process.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeRoleOutcome {
    /// Everything the role wrote to stdout, within the caller's bound.
    pub stdout: Vec<u8>,
    /// Everything the role wrote to stderr, within the caller's bound.
    pub stderr: Vec<u8>,
    /// The process exit status.
    pub return_code: i32,
}

/// A private role process could not be run, or did not complete safely.
#[derive(Debug, thiserror::Error)]
pub enum NativeRoleError {
    /// The process could not be started, timed out, or failed I/O.
    #[error("{0}")]
    Transport(String),
    /// stdout or stderr exceeded its declared bound.
    ///
    /// Deliberately a distinct variant: an oversized response means the process
    /// violated its own output contract, not that a transient transport failure
    /// occurred, so each caller maps it into its own protocol-violation error
    /// instead of treating it as retryable.
    #[error("{0}")]
    ResponseTooLarge(String),
}

/// Whether a role process exhibits an allocation-failure signature.
///
/// An allocation not stopped by earlier template fuel guards makes the role's
/// own allocator abort (`SIGABRT`) or fail once the data-segment cap bounds it.
/// That is deterministic and would recur on every retry, so callers must treat
/// it as a permanent rejection, never a transient transport failure.
#[must_use]
pub fn is_capped_allocation_abort(return_code: i32, stderr: &[u8]) -> bool {
    return_code == -libc::SIGABRT || contains(stderr, ALLOCATION_FAILURE_MARKER)
}

/// Run one private native role process with bounded, cancellation-safe I/O.
///
/// `role_label` names the role in transport-error messages only (for example
/// `"native AIPerfSweep validator"`); it never carries tenant-authored content.
///
/// # Errors
///
/// [`NativeRoleError::Transport`] when the process cannot be started, times
/// out, or fails I/O; [`NativeRoleError::ResponseTooLarge`] when stdout or
/// stderr exceeds its bound. The child is terminated — and killed if it ignores
/// the signal — on every failure path, including cancellation.
///
/// The argument list is one parameter per independent bound: the clock, the
/// executable, the argv, the request, two separate size limits, the deadline
/// and the role label. Bundling them into a params struct would move the same
/// list one level down and change a signature that create, sweep and admission
/// are already wiring against, without adding a constraint.
#[allow(clippy::too_many_arguments)]
pub async fn run_bounded_native_role(
    clock: &EngineClock,
    binary: &Path,
    args: &[&str],
    request: &[u8],
    max_response_bytes: usize,
    max_stderr_bytes: usize,
    timeout_seconds: f64,
    role_label: &str,
) -> Result<NativeRoleOutcome, NativeRoleError> {
    let budget = Duration::from_secs_f64(timeout_seconds.max(0.0));
    // The clock's monotonic reading at entry. `terminate` needs the budget the
    // call has LEFT, not the budget it started with: a child that burned the
    // whole deadline must be killed immediately, not granted a fresh grace.
    let started_ns = clock.now_ns();

    let child = Command::new(binary)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|error| spawn_transport_error(role_label, &error))?;

    // The child is owned by a supervisor task, not by this future. Rust cancels
    // a future by dropping it and a `Drop` cannot await, so a child owned here
    // could only ever be hard-killed on cancellation — and a SIGKILL issued
    // alongside a SIGTERM does not give the SIGTERM handler a runnable
    // opportunity, because the kill may win first. The supervisor outlives the
    // caller, so it can run the whole termination: SIGTERM, the grace the
    // budget still allows, then SIGKILL and a bounded reap. That is what
    // Python's `except BaseException: await _terminate_process()` does.
    let (mut result_tx, result_rx) = tokio::sync::oneshot::channel();
    let supervisor_clock = clock.clone();
    let label = role_label.to_owned();
    // The supervisor outlives this borrow, so the request is owned by it.
    let request = request.to_vec();
    tokio::task::spawn_local(async move {
        let mut child = child;
        let exchange = exchange(&mut child, &request, max_response_bytes, max_stderr_bytes);
        // The deadline covers spawning too, so the race gets what is left of it
        // rather than the whole budget.
        let left = remaining(&supervisor_clock, started_ns, budget);
        // Three-way: the exchange, the deadline, and the caller going away.
        // Racing the caller's closure is what makes cancellation immediate —
        // without it a cancelled hung child would run to its full original
        // timeout, because the supervisor would only notice at the send.
        let gone = result_tx.closed();
        let outcome = match race3(exchange, supervisor_clock.sleep(left), gone).await {
            Three::First(Ok(outcome)) => Ok(outcome),
            Three::First(Err(error)) => Err(error),
            Three::Second(()) => Err(NativeRoleError::Transport(format!("{label} timed out"))),
            Three::Third(()) => {
                // The caller is gone. Nothing will receive a result, so the
                // only thing left to do is the termination.
                terminate(
                    &mut child,
                    &supervisor_clock,
                    remaining(&supervisor_clock, started_ns, budget),
                )
                .await;
                return;
            }
        };

        // A failed exchange leaves a child to reap, and the cleanup is awaited
        // BEFORE the result is sent: Python awaits `_terminate_process` on these
        // paths too, so returning first would let the caller observe a failure
        // while the child is still alive.
        if outcome.is_err() {
            terminate(
                &mut child,
                &supervisor_clock,
                remaining(&supervisor_clock, started_ns, budget),
            )
            .await;
        }
        // A failed send here means the caller left during the cleanup; the
        // child has already been dealt with either way.
        let _ = result_tx.send(outcome);
    });

    match result_rx.await {
        Ok(outcome) => outcome,
        // The supervisor was cancelled before it could answer — runtime
        // shutdown. Its own drop is the last resort.
        Err(_) => Err(NativeRoleError::Transport(format!(
            "{role_label} did not complete"
        ))),
    }
}

/// Classify a spawn failure without exposing the executable, argv, or error payload.
///
/// `ErrorKind` is a closed enum and a raw OS error is numeric. The payload is
/// deliberately discarded: unlike the numeric cause, it may contain a path or
/// other credential-bearing source text.
fn spawn_transport_error(role_label: &str, error: &std::io::Error) -> NativeRoleError {
    let classification = match error.raw_os_error() {
        Some(code) => format!("{:?} (os error {code})", error.kind()),
        None => format!("{:?}", error.kind()),
    };
    NativeRoleError::Transport(format!("could not start {role_label}: {classification}"))
}

/// The budget left after `started_ns`, saturating at zero.
///
/// A child that consumed the whole deadline gets no termination grace at all:
/// the SIGTERM stage is skipped and it is killed immediately. That is what
/// keeps a hung or SIGTERM-ignoring child from pushing the caller past its own
/// budget — the admission webhook's apiserver-side `timeoutSeconds` bounds the
/// entire HTTP round trip, so an extra unconditional grace would exceed it.
fn remaining(clock: &EngineClock, started_ns: i64, budget: Duration) -> Duration {
    let elapsed_ns = clock.now_ns().saturating_sub(started_ns).max(0);
    let elapsed = Duration::from_nanos(u64::try_from(elapsed_ns).unwrap_or(u64::MAX));
    budget.saturating_sub(elapsed)
}

/// Which of three futures resolved first.
enum Three<T> {
    /// The exchange finished.
    First(T),
    /// The deadline elapsed.
    Second(()),
    /// The caller went away.
    Third(()),
}

/// Race an exchange against its deadline and against the caller's departure.
///
/// The third arm is what makes cancellation immediate: a caller that is
/// cancelled or dropped closes its receiver, and the supervisor has to notice
/// then rather than at the send, or a hung child would run to its full original
/// timeout before anything reaped it.
async fn race3<F, S, G>(exchange: F, sleep: S, gone: G) -> Three<F::Output>
where
    F: std::future::Future,
    S: std::future::Future<Output = ()>,
    G: std::future::Future<Output = ()>,
{
    futures::pin_mut!(exchange);
    futures::pin_mut!(sleep);
    futures::pin_mut!(gone);
    let deadline_or_gone = futures::future::select(sleep, gone);
    futures::pin_mut!(deadline_or_gone);
    match futures::future::select(exchange, deadline_or_gone).await {
        futures::future::Either::Left((output, _)) => Three::First(output),
        futures::future::Either::Right((futures::future::Either::Left(((), _)), _)) => {
            Three::Second(())
        }
        futures::future::Either::Right((futures::future::Either::Right(((), _)), _)) => {
            Three::Third(())
        }
    }
}

/// The result of racing the exchange against its deadline.
enum Race<T> {
    /// The exchange finished (successfully or not) before the deadline.
    Completed(T),
    /// The deadline elapsed first.
    TimedOut,
}

/// Race a future against a sleep, preferring the future when both are ready.
async fn race<F, S>(future: F, sleep: S) -> Race<F::Output>
where
    F: std::future::Future,
    S: std::future::Future<Output = ()>,
{
    futures::pin_mut!(future);
    futures::pin_mut!(sleep);
    match futures::future::select(future, sleep).await {
        futures::future::Either::Left((output, _)) => Race::Completed(output),
        futures::future::Either::Right(((), _)) => Race::TimedOut,
    }
}

/// Write the request, close stdin, and read both streams under their bounds.
///
/// A child may exit — successfully or not — before consuming its whole
/// request, which surfaces here as `BrokenPipe`. That is not by itself a
/// transport failure: the reads and the wait still run and the exit status
/// classifies the outcome, which is what keeps the child's own diagnostic
/// (already bounded and redacted by the caller) reachable. A request whose
/// write failed is never reported as accepted: a child that closes the pipe and
/// then exits 0 is a transport failure.
///
/// Every other write error stays fatal. The child would still see a request
/// ending in a clean EOF, so it could answer with its own rejection — turning
/// an infrastructure fault into a denial of a valid object.
async fn exchange(
    child: &mut Child,
    request: &[u8],
    max_response_bytes: usize,
    max_stderr_bytes: usize,
) -> Result<NativeRoleOutcome, NativeRoleError> {
    let mut closed_early = None;
    if let Some(mut stdin) = child.stdin.take() {
        if let Err(error) = stdin.write_all(request).await {
            if error.kind() != std::io::ErrorKind::BrokenPipe {
                return Err(NativeRoleError::Transport(format!(
                    "native role request write failed: {error}"
                )));
            }
            tracing::debug!(
                error = %error,
                "native role stopped reading its request before it was delivered"
            );
            closed_early = Some(error);
        }
        // Closing stdin is what tells the role its request is complete.
        drop(stdin);
    }
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| NativeRoleError::Transport("native role stdout was not piped".to_owned()))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| NativeRoleError::Transport("native role stderr was not piped".to_owned()))?;

    let (stdout, stderr) = futures::try_join!(
        read_bounded(stdout, max_response_bytes),
        read_bounded(stderr, max_stderr_bytes),
    )?;
    let status = child
        .wait()
        .await
        .map_err(|error| NativeRoleError::Transport(format!("native role wait failed: {error}")))?;
    let return_code = exit_code(status);
    if return_code == 0
        && let Some(error) = closed_early
    {
        return Err(NativeRoleError::Transport(format!(
            "native role exited successfully without receiving its request: {error}"
        )));
    }
    Ok(NativeRoleOutcome {
        stdout,
        stderr,
        return_code,
    })
}

/// Read a stream to EOF, refusing to accumulate past `limit`.
async fn read_bounded<R>(mut reader: R, limit: usize) -> Result<Vec<u8>, NativeRoleError>
where
    R: tokio::io::AsyncRead + Unpin,
{
    let mut collected = Vec::new();
    let mut chunk = vec![0_u8; READ_CHUNK];
    loop {
        let read = reader.read(&mut chunk).await.map_err(|error| {
            NativeRoleError::Transport(format!("native role output read failed: {error}"))
        })?;
        if read == 0 {
            return Ok(collected);
        }
        if collected.len() + read > limit {
            return Err(NativeRoleError::ResponseTooLarge(
                "native role response exceeded its byte limit".to_owned(),
            ));
        }
        collected.extend_from_slice(&chunk[..read]);
    }
}

/// Terminate then kill the child, spending only the budget the deadline leaves.
///
/// The SIGTERM grace is `min(TERMINATE_GRACE, remaining)` — zero once the
/// budget is spent, so a timed-out hung child is killed immediately — and the
/// final reap waits at most [`REAP_TIMEOUT`] past a SIGKILL.
async fn terminate(child: &mut Child, clock: &EngineClock, remaining: Duration) {
    let Some(pid) = child.id() else {
        return;
    };
    signal(child, pid, Signal::Terminate);

    let grace = TERMINATE_GRACE.min(remaining);
    if !grace.is_zero() {
        let wait = child.wait();
        if let Race::Completed(_) = race(wait, clock.sleep(grace)).await {
            return;
        }
    }

    signal(child, pid, Signal::Kill);
    let wait = child.wait();
    if let Race::TimedOut = race(wait, clock.sleep(REAP_TIMEOUT)).await {
        tracing::warn!(
            pid,
            "native role process did not exit within {}s of SIGKILL; leaving the reap to the runtime",
            REAP_TIMEOUT.as_secs()
        );
    }
}

/// The two termination stages.
#[derive(Clone, Copy)]
enum Signal {
    /// Ask the child to exit, giving it a chance to clean up.
    Terminate,
    /// Kill the child outright.
    Kill,
}

/// Send one termination stage to `pid`.
///
/// Unix has a genuine two-stage termination: SIGTERM, then SIGKILL. Windows has
/// no SIGTERM, so both stages are a hard kill — the child is not given a chance
/// to clean up, which is a real behavioural difference and the reason the
/// grace period is spent on a process that has already been killed there.
#[cfg(unix)]
fn signal(_child: &mut Child, pid: u32, stage: Signal) {
    let number = match stage {
        Signal::Terminate => libc::SIGTERM,
        Signal::Kill => libc::SIGKILL,
    };
    // SAFETY: `pid` came from a live child of this process, and neither signal
    // has memory-safety consequences for the caller.
    unsafe { libc::kill(pid as libc::pid_t, number) };
}

/// Send one termination stage to the child.
///
/// Windows has no SIGTERM and no portable way to send one, so both stages are
/// `Child::start_kill`, which terminates the process outright. The grace period
/// is therefore spent on a process that has already been killed — a real
/// behavioural difference from Unix, and the reason this takes the child rather
/// than only its pid.
#[cfg(not(unix))]
fn signal(child: &mut Child, _pid: u32, _stage: Signal) {
    let _ = child.start_kill();
}

/// The exit code, or the negated signal for a signalled process.
fn exit_code(status: std::process::ExitStatus) -> i32 {
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return -signal;
        }
    }
    status.code().unwrap_or(-1)
}

/// Schema version of the private `--kube-validate-sweep` success acknowledgement.
pub const SWEEP_MATERIALIZATION_SCHEMA_VERSION: &str = "aiperf.kube-sweep-materialization.v1";

/// The private sweep validator's success acknowledgement: the role's exit-0
/// stdout. The validator (the `aiperf` binary's `--kube-validate-sweep` role)
/// serializes it and the operator verifies it, so one definition owns the wire
/// shape. It deliberately carries no credential material: per-child private
/// slots never leave the bound controller except through the operator-validated
/// staging Secret.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SweepMaterializationAck {
    /// [`SWEEP_MATERIALIZATION_SCHEMA_VERSION`].
    pub schema_version: String,
    /// [`sweep_request_digest`] of the exact request bytes the role read.
    pub source_digest: String,
    /// The admitted sweep's `metadata.name`.
    pub sweep_name: String,
    /// The admitted sweep's `metadata.namespace`.
    pub sweep_namespace: String,
    /// The admitted sweep's `metadata.uid`.
    pub sweep_uid: String,
    /// The admitted sweep's `metadata.generation`.
    pub sweep_generation: i64,
}

/// The acknowledgement's `sourceDigest` for one request: `sha256:<hex>` over the
/// exact bytes written to the role's stdin.
#[must_use]
pub fn sweep_request_digest(request: &[u8]) -> String {
    use sha2::Digest as _;
    format!("sha256:{:x}", sha2::Sha256::digest(request))
}

/// Why a sweep validator's success acknowledgement was refused. The variants
/// name the violated field and never echo the child's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepAckMismatch {
    /// stdout was not exactly one acknowledgement object.
    Malformed,
    /// `schemaVersion` is not [`SWEEP_MATERIALIZATION_SCHEMA_VERSION`].
    SchemaVersion,
    /// `sourceDigest` does not bind the request that was sent.
    SourceDigest,
    /// `sweepName`, `sweepNamespace`, `sweepUid` or `sweepGeneration` names a
    /// different object than the projected request.
    Identity,
}

impl std::fmt::Display for SweepAckMismatch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Malformed => "malformed acknowledgement",
            Self::SchemaVersion => "unexpected acknowledgement schema version",
            Self::SourceDigest => "acknowledgement digest does not bind the request",
            Self::Identity => "acknowledgement names a different sweep",
        })
    }
}

/// Verify a `--kube-validate-sweep` exit-0 stdout against the request sent.
///
/// `request` is the exact serialized request and `projected` the
/// [`identity_projected_request`] value it was serialized from. Exit 0 alone is
/// not a verdict: only an acknowledgement for this schema, this request digest
/// and this sweep identity is.
///
/// # Errors
///
/// The [`SweepAckMismatch`] naming the first violated part of the contract.
pub fn verify_sweep_materialization_ack(
    stdout: &[u8],
    request: &[u8],
    projected: &Value,
) -> Result<SweepMaterializationAck, SweepAckMismatch> {
    let ack: SweepMaterializationAck =
        serde_json::from_slice(stdout).map_err(|_| SweepAckMismatch::Malformed)?;
    if ack.schema_version != SWEEP_MATERIALIZATION_SCHEMA_VERSION {
        return Err(SweepAckMismatch::SchemaVersion);
    }
    if ack.source_digest != sweep_request_digest(request) {
        return Err(SweepAckMismatch::SourceDigest);
    }
    let metadata = projected.get("metadata");
    let field = |key: &str| metadata.and_then(|m| m.get(key));
    let identity_matches = field("name").and_then(Value::as_str) == Some(ack.sweep_name.as_str())
        && field("namespace").and_then(Value::as_str) == Some(ack.sweep_namespace.as_str())
        && field("uid").and_then(Value::as_str) == Some(ack.sweep_uid.as_str())
        && field("generation").and_then(Value::as_i64) == Some(ack.sweep_generation);
    if !identity_matches {
        return Err(SweepAckMismatch::Identity);
    }
    Ok(ack)
}

/// Project one retry-stable private-role request from an admitted CR.
///
/// Kubernetes changes `resourceVersion`, managed fields and `status` between
/// reconciliations; those cannot participate in a request digest, so this keeps
/// only the stable identity metadata plus the opaque `spec`. Shared by every
/// private role whose request shape is "identity + opaque spec".
///
/// # Errors
///
/// A message naming `kind` when the CR is not an object, lacks `metadata` or
/// `spec` objects, or has an invalid identity binding.
pub fn identity_projected_request(body: &Value, kind: &str) -> Result<Value, String> {
    let Some(object) = body.as_object() else {
        return Err(format!("admitted {kind} must be an object"));
    };
    let (Some(metadata), Some(spec)) = (
        object.get("metadata").and_then(Value::as_object),
        object.get("spec").and_then(Value::as_object),
    ) else {
        return Err(format!(
            "admitted {kind} must contain metadata and spec objects"
        ));
    };

    let api_version = object.get("apiVersion").and_then(Value::as_str);
    let resource_kind = object.get("kind").and_then(Value::as_str);
    let name = non_empty(metadata.get("name"));
    let namespace = non_empty(metadata.get("namespace"));
    let uid = non_empty(metadata.get("uid"));
    // Python rejects a bool here explicitly, because `isinstance(True, int)`.
    let generation = metadata
        .get("generation")
        .filter(|value| !value.is_boolean())
        .and_then(Value::as_i64)
        .filter(|generation| *generation >= 1);
    let creation_timestamp = non_empty(metadata.get("creationTimestamp"));

    let (
        Some(api_version),
        Some(resource_kind),
        Some(name),
        Some(namespace),
        Some(uid),
        Some(generation),
        Some(creation_timestamp),
    ) = (
        api_version,
        resource_kind,
        name,
        namespace,
        uid,
        generation,
        creation_timestamp,
    )
    else {
        return Err(format!("admitted {kind} has an invalid identity binding"));
    };

    Ok(serde_json::json!({
        "apiVersion": api_version,
        "kind": resource_kind,
        "metadata": {
            "name": name,
            "namespace": namespace,
            "uid": uid,
            "generation": generation,
            "creationTimestamp": creation_timestamp,
        },
        "spec": spec,
    }))
}

/// A non-empty string value.
fn non_empty(value: Option<&Value>) -> Option<&str> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
}

/// Strictly parse the closed rejection report a role may write on exit code 2.
///
/// Returns `None` — never an error — for anything that does not match the
/// closed schema exactly, so the caller always has a generic fallback. On
/// success, returns the diagnostics plus whether the native side had to
/// truncate its own findings list.
///
/// `max_bytes` is the caller's own response-size bound; the materializer's
/// opaque run response and the validator's diagnostic-only response have
/// different bounds.
#[must_use]
pub fn parse_kube_config_rejection(
    stdout: &[u8],
    max_bytes: usize,
) -> Option<(Vec<RejectionDiagnostic>, bool)> {
    if stdout.is_empty() || stdout.len() > max_bytes {
        return None;
    }
    let payload: Value = serde_json::from_slice(stdout).ok()?;
    let object = payload.as_object()?;
    // The key set must be exactly this: an extra key is a schema violation,
    // not something to ignore.
    if object.len() != 3
        || !object.contains_key("schemaVersion")
        || !object.contains_key("diagnostics")
        || !object.contains_key("truncated")
    {
        return None;
    }
    if object.get("schemaVersion").and_then(Value::as_str) != Some(REJECTION_SCHEMA_VERSION) {
        return None;
    }
    let diagnostics = object.get("diagnostics")?.as_array()?;
    let truncated = object.get("truncated")?.as_bool()?;
    if diagnostics.is_empty() || diagnostics.len() > MAX_DIAGNOSTICS {
        return None;
    }

    let mut parsed = Vec::with_capacity(diagnostics.len());
    for entry in diagnostics {
        let entry = entry.as_object()?;
        let keys_ok = entry.len() >= 2
            && entry.len() <= 3
            && entry.contains_key("path")
            && entry.contains_key("code")
            && entry
                .keys()
                .all(|key| matches!(key.as_str(), "path" | "code" | "message"));
        if !keys_ok {
            return None;
        }
        let path = entry.get("path")?.as_str()?;
        // Python's `len(str)` counts codepoints; `String::len` counts bytes.
        if path.chars().count() > MAX_PATH_LEN {
            return None;
        }
        // `DiagnosticCode` is a snake_case serde enum; deserializing is the
        // only spelling of it that cannot drift from the wire vocabulary.
        let code: DiagnosticCode = serde_json::from_value(entry.get("code")?.clone()).ok()?;
        let message = match entry.get("message") {
            None | Some(Value::Null) => None,
            Some(Value::String(message)) => {
                // The shared producer permits longer static field guidance.
                // The response's existing byte cap bounds allocation here;
                // status/event summaries apply their own display-size bound.
                // Python normalizes a falsy message to `None` (`if message else
                // None`), so an empty string is absent rather than present.
                if message.is_empty() {
                    None
                } else {
                    Some(message.clone())
                }
            }
            Some(_) => return None,
        };
        // Defence in depth: the native contract guarantees no authored content
        // reaches this payload, but redact anyway.
        parsed.push(RejectionDiagnostic {
            path: aiperf_core::model::exchange::redact::redact_diagnostic(path),
            code,
            message: message
                .map(|message| aiperf_core::model::exchange::redact::redact_diagnostic(&message)),
        });
    }
    Some((parsed, truncated))
}

/// Bounded `path: code[: message]` summary for a status condition or event message.
#[must_use]
pub fn summarize_kube_config_rejection_diagnostics(
    diagnostics: &[RejectionDiagnostic],
    truncated: bool,
) -> String {
    let mut summary = diagnostics
        .iter()
        .map(|diagnostic| {
            let path = if diagnostic.path.is_empty() {
                "<unknown>"
            } else {
                diagnostic.path.as_str()
            };
            let mut summary = format!("{path}: {}", code_spelling(diagnostic.code));
            if let Some(message) = diagnostic
                .message
                .as_deref()
                .filter(|message| !message.is_empty())
            {
                summary.push_str(": ");
                summary.push_str(message);
            }
            summary
        })
        .collect::<Vec<_>>()
        .join("; ");
    if truncated {
        summary.push_str(" (additional findings omitted)");
    }
    if summary.chars().count() > MAX_REJECTION_REASON_LEN {
        let kept: String = summary.chars().take(MAX_REJECTION_REASON_LEN - 1).collect();
        summary = format!("{kept}…");
    }
    summary
}

/// The wire spelling of a diagnostic code.
///
/// Read back through serde rather than a hand-written `match`, so the summary
/// cannot disagree with what the parser accepts.
fn code_spelling(code: DiagnosticCode) -> String {
    serde_json::to_value(code)
        .ok()
        .and_then(|value| value.as_str().map(str::to_owned))
        .unwrap_or_else(|| "invalid".to_owned())
}

/// Whether `haystack` contains `needle`.
fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn spawn_error_keeps_the_closed_kind_and_drops_the_payload() {
        let error = std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "https://user:synthetic-secret@host/v1?api_key=synthetic-secret",
        );
        let message = spawn_transport_error("native test role", &error).to_string();
        assert!(message.contains("PermissionDenied"), "{message}");
        assert!(!message.contains("synthetic-secret"), "{message}");
        assert!(!message.contains("https://"), "{message}");
    }

    #[test]
    fn spawn_error_keeps_the_numeric_os_cause() {
        let error = std::io::Error::from_raw_os_error(11);
        let message = spawn_transport_error("native test role", &error).to_string();
        assert!(message.contains("os error 11"), "{message}");
    }

    fn sweep_projection() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfSweep",
            "metadata": {
                "name": "s", "namespace": "ns", "uid": "uid-1",
                "generation": 4, "creationTimestamp": "2026-10-26T00:00:00Z",
            },
            "spec": {"image": "img:test"},
        })
    }

    fn sweep_ack(request: &[u8]) -> Value {
        json!({
            "schemaVersion": SWEEP_MATERIALIZATION_SCHEMA_VERSION,
            "sourceDigest": sweep_request_digest(request),
            "sweepName": "s",
            "sweepNamespace": "ns",
            "sweepUid": "uid-1",
            "sweepGeneration": 4,
        })
    }

    #[test]
    fn a_bound_sweep_acknowledgement_verifies() {
        let projected = sweep_projection();
        let request = serde_json::to_vec(&projected).unwrap();
        let stdout = serde_json::to_vec(&sweep_ack(&request)).unwrap();
        let ack = verify_sweep_materialization_ack(&stdout, &request, &projected).unwrap();
        assert_eq!(ack.sweep_generation, 4);
        assert!(ack.source_digest.starts_with("sha256:"));
    }

    #[test]
    fn a_drifted_sweep_acknowledgement_is_refused() {
        let projected = sweep_projection();
        let request = serde_json::to_vec(&projected).unwrap();
        let drift = |key: &str, value: Value| {
            let mut ack = sweep_ack(&request);
            ack[key] = value;
            serde_json::to_vec(&ack).unwrap()
        };
        let mut extra = sweep_ack(&request);
        extra["credential"] = json!("x");
        for (label, stdout, expected) in [
            ("empty", Vec::new(), SweepAckMismatch::Malformed),
            ("garbage", b"ok".to_vec(), SweepAckMismatch::Malformed),
            (
                "unknown field",
                serde_json::to_vec(&extra).unwrap(),
                SweepAckMismatch::Malformed,
            ),
            (
                "schema",
                drift(
                    "schemaVersion",
                    json!("aiperf.kube-sweep-materialization.v2"),
                ),
                SweepAckMismatch::SchemaVersion,
            ),
            (
                "digest",
                drift(
                    "sourceDigest",
                    json!(sweep_request_digest(b"another request")),
                ),
                SweepAckMismatch::SourceDigest,
            ),
            (
                "name",
                drift("sweepName", json!("t")),
                SweepAckMismatch::Identity,
            ),
            (
                "namespace",
                drift("sweepNamespace", json!("other")),
                SweepAckMismatch::Identity,
            ),
            (
                "uid",
                drift("sweepUid", json!("uid-2")),
                SweepAckMismatch::Identity,
            ),
            (
                "generation",
                drift("sweepGeneration", json!(3)),
                SweepAckMismatch::Identity,
            ),
        ] {
            assert_eq!(
                verify_sweep_materialization_ack(&stdout, &request, &projected),
                Err(expected),
                "{label}"
            );
        }
    }

    fn admitted() -> Value {
        json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1",
            "kind": "AIPerfJob",
            "metadata": {
                "name": "bench", "namespace": "ns", "uid": "uid-1",
                "generation": 3, "creationTimestamp": "2026-10-26T00:00:00Z",
                "resourceVersion": "42", "managedFields": [{"x": 1}],
            },
            "spec": {"benchmark": {"endpoint": {"urls": ["http://x"]}}},
            "status": {"phase": "Running"},
        })
    }

    #[test]
    fn the_projection_keeps_only_stable_identity_and_spec() {
        let projected = identity_projected_request(&admitted(), "AIPerfJob").expect("valid");
        assert_eq!(projected["metadata"]["name"], json!("bench"));
        assert_eq!(projected["metadata"]["generation"], json!(3));
        assert_eq!(
            projected["spec"]["benchmark"]["endpoint"]["urls"][0],
            json!("http://x")
        );
        // The unstable fields must not participate in a request digest.
        assert!(projected["metadata"].get("resourceVersion").is_none());
        assert!(projected["metadata"].get("managedFields").is_none());
        assert!(projected.get("status").is_none());
        assert_eq!(
            projected.as_object().expect("object").len(),
            4,
            "exactly apiVersion, kind, metadata and spec"
        );
    }

    #[test]
    fn the_projection_refuses_a_bad_identity_binding() {
        let mut body = admitted();
        body["metadata"]["generation"] = json!(0);
        assert!(
            identity_projected_request(&body, "AIPerfJob")
                .expect_err("must refuse")
                .contains("invalid identity binding")
        );

        let mut body = admitted();
        body["metadata"]["uid"] = json!("");
        assert!(identity_projected_request(&body, "AIPerfJob").is_err());

        let mut body = admitted();
        body["metadata"]["generation"] = json!(true);
        assert!(
            identity_projected_request(&body, "AIPerfJob").is_err(),
            "a bool is not an integer generation"
        );

        assert!(
            identity_projected_request(&json!([]), "AIPerfJob")
                .expect_err("must refuse")
                .contains("must be an object")
        );
        assert!(
            identity_projected_request(&json!({"metadata": {}}), "AIPerfJob")
                .expect_err("must refuse")
                .contains("metadata and spec objects")
        );
    }

    fn report(diagnostics: Value, truncated: bool) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "schemaVersion": REJECTION_SCHEMA_VERSION,
            "diagnostics": diagnostics,
            "truncated": truncated,
        }))
        .expect("serialize")
    }

    #[test]
    fn a_well_formed_report_parses() {
        let stdout = report(
            json!([
                {"path": "benchmark.endpoint", "code": "missing_field"},
                {"path": "benchmark.timeout", "code": "out_of_range", "message": "must be positive"},
            ]),
            true,
        );
        let (diagnostics, truncated) = parse_kube_config_rejection(&stdout, 4096).expect("parses");
        assert_eq!(diagnostics.len(), 2);
        assert_eq!(diagnostics[0].path, "benchmark.endpoint");
        assert_eq!(diagnostics[0].code, DiagnosticCode::MissingField);
        assert_eq!(diagnostics[1].message.as_deref(), Some("must be positive"));
        assert!(truncated);
    }

    #[test]
    fn producer_reports_keep_long_messages_within_the_response_byte_bound() {
        use aiperf_core::kubernetes_contracts::diagnostics::RejectionReport;

        for repetitions in [8, 40] {
            let message =
                "accepted dataset forms: file requires path or records. ".repeat(repetitions);
            assert!(message.len() > 256);
            let diagnostic = RejectionDiagnostic {
                message: Some(message.clone()),
                ..RejectionDiagnostic::new(
                    "benchmark.datasets[0].blockSize",
                    DiagnosticCode::InvalidValue,
                )
            };
            let stdout = serde_json::to_vec(&RejectionReport::new(vec![diagnostic]))
                .expect("serialize producer report");
            let (diagnostics, truncated) = parse_kube_config_rejection(&stdout, stdout.len())
                .expect("producer guidance within the full response bound");
            assert!(!truncated);
            assert_eq!(diagnostics[0].message.as_deref(), Some(message.as_str()));
            let summary = summarize_kube_config_rejection_diagnostics(&diagnostics, truncated);
            assert!(summary.starts_with("benchmark.datasets[0].blockSize: invalid_value:"));
            assert!(summary.chars().count() <= MAX_REJECTION_REASON_LEN);
            assert!(parse_kube_config_rejection(&stdout, stdout.len() - 1).is_none());
        }
    }

    #[test]
    fn anything_off_schema_is_refused_rather_than_approximated() {
        let cases: Vec<Vec<u8>> = vec![
            b"".to_vec(),
            b"not json".to_vec(),
            // Wrong schema version.
            serde_json::to_vec(&json!({
                "schemaVersion": "aiperf.kube-config-rejection.v2",
                "diagnostics": [{"path": "a", "code": "invalid"}],
                "truncated": false,
            }))
            .expect("serialize"),
            // An extra key.
            serde_json::to_vec(&json!({
                "schemaVersion": REJECTION_SCHEMA_VERSION,
                "diagnostics": [{"path": "a", "code": "invalid"}],
                "truncated": false,
                "extra": 1,
            }))
            .expect("serialize"),
            // An empty diagnostics list.
            report(json!([]), false),
            // An unknown code.
            report(json!([{"path": "a", "code": "not_a_code"}]), false),
            // A path over the bound.
            report(
                json!([{"path": "x".repeat(MAX_PATH_LEN + 1), "code": "invalid"}]),
                false,
            ),
            // A non-string path.
            report(json!([{"path": 1, "code": "invalid"}]), false),
        ];
        for case in cases {
            assert!(
                parse_kube_config_rejection(&case, 4096).is_none(),
                "must refuse {}",
                String::from_utf8_lossy(&case)
            );
        }
        // Over the caller's own byte bound.
        let stdout = report(json!([{"path": "a", "code": "invalid"}]), false);
        assert!(parse_kube_config_rejection(&stdout, 4).is_none());
    }

    #[test]
    fn the_summary_preserves_a_nonempty_diagnostic_message() {
        let stdout = report(
            json!([{"path": "", "code": "invalid",
                    "message": "the rejection cause is not a closed Config-v2 diagnostic"}]),
            false,
        );
        let (diagnostics, truncated) = parse_kube_config_rejection(&stdout, 4096).expect("parses");
        assert_eq!(
            summarize_kube_config_rejection_diagnostics(&diagnostics, truncated),
            "<unknown>: invalid: the rejection cause is not a closed Config-v2 diagnostic"
        );
        let empty_message = RejectionDiagnostic {
            path: "a".to_owned(),
            code: DiagnosticCode::Invalid,
            message: Some(String::new()),
        };
        assert_eq!(
            summarize_kube_config_rejection_diagnostics(&[empty_message], false),
            "a: invalid"
        );
    }

    #[test]
    fn the_summary_is_bounded_and_marks_truncation() {
        let diagnostics = vec![
            RejectionDiagnostic {
                path: "a".to_owned(),
                code: DiagnosticCode::Invalid,
                message: None,
            },
            RejectionDiagnostic {
                path: String::new(),
                code: DiagnosticCode::Conflict,
                message: None,
            },
        ];
        assert_eq!(
            summarize_kube_config_rejection_diagnostics(&diagnostics, false),
            "a: invalid; <unknown>: conflict"
        );
        assert_eq!(
            summarize_kube_config_rejection_diagnostics(&diagnostics, true),
            "a: invalid; <unknown>: conflict (additional findings omitted)"
        );

        let many: Vec<RejectionDiagnostic> = (0..40)
            .map(|index| RejectionDiagnostic {
                path: format!("field{index}"),
                code: DiagnosticCode::Invalid,
                message: None,
            })
            .collect();
        let summary = summarize_kube_config_rejection_diagnostics(&many, false);
        assert_eq!(summary.chars().count(), MAX_REJECTION_REASON_LEN);
        assert!(summary.ends_with('…'));
    }

    #[test]
    fn a_capped_allocation_abort_is_recognised() {
        assert!(is_capped_allocation_abort(-libc::SIGABRT, b""));
        assert!(is_capped_allocation_abort(
            134,
            b"memory allocation of 4096 bytes failed"
        ));
        assert!(!is_capped_allocation_abort(1, b"some other failure"));
        assert!(!is_capped_allocation_abort(0, b""));
    }
}
