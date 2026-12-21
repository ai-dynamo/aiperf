// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded private admission-time validation for AIPerfJob.
//!
//! The port of the Python AIPerf operator's job validator. This is deliberately
//! not a second job-validation implementation: it runs the installed native
//! binary's private `--kube-validate-job` role, which performs the exact same
//! Config-v2 resolution, credential-transport safety check, worker-replica
//! derivation, and controller-projection credential classification that
//! `--kube-materialize-job` runs, minus the endpoint probe and memory
//! estimate. The operator never opens `spec.benchmark`; a rejection carries
//! only a closed, value-free diagnostic contract. Mirrors
//! [`crate::operator::http::sweep_validator`] exactly.

use std::path::Path;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::native_binary::resolve_native_binary;
use crate::operator::engine::native_role::{
    NativeRoleError, identity_projected_request, is_capped_allocation_abort,
    parse_kube_config_rejection, run_bounded_native_role,
    summarize_kube_config_rejection_diagnostics,
};
use aiperf_core::model::exchange::diagnostics::RejectionDiagnostic;
use serde_json::Value;

/// `_MAX_REQUEST_BYTES`: an admitted CR serialized over the role's stdin must
/// not exceed 4 MiB.
pub const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;
/// `_MAX_RESPONSE_BYTES`: the role's stdout is bounded at 64 KiB.
pub const MAX_RESPONSE_BYTES: usize = 64 * 1024;
/// `_MAX_STDERR_BYTES`: the role's stderr is bounded at 64 KiB.
pub const MAX_STDERR_BYTES: usize = 64 * 1024;
/// `_ROLE_LABEL`.
const ROLE_LABEL: &str = "native AIPerfJob validator";

/// The outcome of running the private job validator.
///
/// The three Python exception classes collapse into one error enum; the
/// admission dispatch (`admission.validate_via_native_role`) turns
/// [`JobValidationError::Rejected`] into a denial and lets the other two
/// propagate as an infrastructure failure, resolved through the configured
/// `failurePolicy` (`Ignore` admits, `Fail` denies).
#[derive(Debug, thiserror::Error)]
pub enum JobValidationError {
    /// Native validation permanently rejected the admitted AIPerfJob.
    ///
    /// `summary` is the bounded, value-free `path: code` digest built by
    /// `summarize_kube_config_rejection_diagnostics` (e.g.
    /// `"spec.benchmark.dataset.type: invalid_value"`) or a fixed
    /// operator-authored explanation; neither ever carries tenant-authored
    /// content.
    #[error("{message}")]
    Rejected {
        /// The full error message.
        message: String,
        /// The bounded, value-free digest — exactly the AdmissionReview
        /// denial message.
        summary: String,
        /// The parsed rejection diagnostics.
        diagnostics: Vec<RejectionDiagnostic>,
    },
    /// The validator's response violated its closed contract.
    #[error("{0}")]
    Protocol(String),
    /// The validator process could not be run or did not complete safely.
    #[error("{0}")]
    Transport(String),
}

/// Project one retry-stable native validation request from the admitted CR.
pub fn validation_request(body: &Value) -> Result<Value, String> {
    identity_projected_request(body, "AIPerfJob")
}

/// Build the rejection from one exit-code-2 payload.
///
/// Falls back to a fixed generic summary when `stdout` is absent or fails
/// the closed schema's strict parse — never a protocol error, since a
/// malformed rejection payload is not a different failure mode than "no
/// diagnostics available".
fn rejected_from_stdout(stdout: &[u8], message: &str) -> JobValidationError {
    let (diagnostics, truncated): (Vec<RejectionDiagnostic>, bool) =
        parse_kube_config_rejection(stdout, MAX_RESPONSE_BYTES).unwrap_or_default();
    let summary = if diagnostics.is_empty() {
        "job: invalid".to_owned()
    } else {
        summarize_kube_config_rejection_diagnostics(&diagnostics, truncated)
    };
    JobValidationError::Rejected {
        message: message.to_owned(),
        summary,
        diagnostics,
    }
}

/// Validate one admitted AIPerfJob through the installed native binary.
///
/// Runs the private `--kube-validate-job` role with no network or cluster
/// access. `body` is serialized as supplied by the admission review; this
/// function never inspects or transforms `spec.benchmark`.
///
/// # Errors
///
/// [`JobValidationError::Rejected`] on rejection,
/// [`JobValidationError::Protocol`] on a malformed response, or
/// [`JobValidationError::Transport`] if the role could not run or timed out.
pub async fn validate_admitted_job(
    body: &Value,
    clock: &EngineClock,
    native_binary: Option<&Path>,
    timeout_seconds: f64,
) -> Result<(), JobValidationError> {
    let request_body = validation_request(body).map_err(JobValidationError::Protocol)?;
    let request = serde_json::to_vec(&request_body).map_err(|error| {
        JobValidationError::Protocol(format!("validation request is not serializable: {error}"))
    })?;
    if request.len() > MAX_REQUEST_BYTES {
        return Err(JobValidationError::Rejected {
            message: "admitted AIPerfJob exceeds native validation limit".to_owned(),
            summary: "job: too_large".to_owned(),
            diagnostics: Vec::new(),
        });
    }
    let binary = match native_binary {
        Some(binary) => binary.to_path_buf(),
        None => resolve_native_binary(None)
            .map_err(|error| JobValidationError::Transport(error.to_string()))?,
    };
    let outcome = match run_bounded_native_role(
        clock,
        &binary,
        &["--kube-validate-job"],
        &request,
        MAX_RESPONSE_BYTES,
        MAX_STDERR_BYTES,
        timeout_seconds,
        ROLE_LABEL,
    )
    .await
    {
        Ok(outcome) => outcome,
        Err(NativeRoleError::ResponseTooLarge(_)) => {
            return Err(JobValidationError::Protocol(
                "native job validation response exceeded its byte limit".to_owned(),
            ));
        }
        Err(NativeRoleError::Transport(error)) => {
            return Err(JobValidationError::Transport(error));
        }
    };
    if outcome.return_code == 0 {
        // The validation role's success contract is exit 0 with EMPTY stdout. A
        // child that exits 0 while printing anything (a wrong binary, a
        // truncated or garbled run) has not proven a verdict, so it is a
        // protocol violation resolved by the failure policy, not an admission.
        if outcome.stdout.is_empty() {
            return Ok(());
        }
        return Err(JobValidationError::Protocol(
            "native job validation succeeded with an unexpected response".to_owned(),
        ));
    }
    if is_capped_allocation_abort(outcome.return_code, &outcome.stderr) {
        // A deterministic abort from an allocation not stopped by earlier
        // fuel guards would recur on every retry, so it is a permanent
        // rejection, never a transport failure the operator would retry forever.
        return Err(JobValidationError::Rejected {
            message: "native AIPerfJob validator aborted while expanding Config-v2 templates"
                .to_owned(),
            summary: "job: too_large".to_owned(),
            diagnostics: Vec::new(),
        });
    }
    if outcome.return_code == 2 {
        return Err(rejected_from_stdout(
            &outcome.stdout,
            "native Config-v2 validation rejected the admitted AIPerfJob",
        ));
    }
    let diagnostics = aiperf_core::model::exchange::redact::redact_error_detail(
        String::from_utf8_lossy(&outcome.stderr).trim(),
    );
    let message = if diagnostics.is_empty() {
        format!(
            "native AIPerfJob validator exited with code {}",
            outcome.return_code
        )
    } else {
        format!(
            "native AIPerfJob validator exited with code {}: {diagnostics}",
            outcome.return_code
        )
    };
    Err(JobValidationError::Transport(message))
}
