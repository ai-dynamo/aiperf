// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded private admission-time validation for AIPerfSweep.
//!
//! The port of the Python AIPerf operator's sweep validator. This is deliberately
//! not a second sweep-validation implementation: it runs the installed native
//! binary's private `--kube-validate-sweep` role, which performs the exact
//! same Config-v2 + sweep-plan validation the native sweep controller
//! (`aiperf --kube-sweep-controller`) runs at the start of every reconcile.
//! The operator never opens `spec.benchmark`/`spec.sweep`; a rejection
//! carries only a closed, value-free diagnostic contract. Mirrors
//! [`crate::operator::http::job_validator`] exactly.

use std::path::Path;

use crate::operator::engine::clock::EngineClock;
use crate::operator::engine::native_binary::resolve_native_binary;
use crate::operator::engine::native_role::{
    NativeRoleError, identity_projected_request, is_capped_allocation_abort,
    parse_kube_config_rejection, run_bounded_native_role,
    summarize_kube_config_rejection_diagnostics, verify_sweep_materialization_ack,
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
const ROLE_LABEL: &str = "native AIPerfSweep validator";

/// The outcome of running the private sweep validator.
///
/// The three Python exception classes collapse into one error enum; the
/// admission dispatch (`admission.validate_via_native_role`) turns
/// [`SweepValidationError::Rejected`] into a denial and lets the other two
/// propagate as an infrastructure failure, resolved through the configured
/// `failurePolicy` (`Ignore` admits, `Fail` denies).
#[derive(Debug, thiserror::Error)]
pub enum SweepValidationError {
    /// Native validation permanently rejected the admitted AIPerfSweep.
    ///
    /// `summary` is the bounded, value-free `path: code` digest of the
    /// rejection diagnostics, safe to surface on the AIPerfSweep status or an
    /// AdmissionReview response; it is built only from `diagnostics` or is a
    /// fixed, operator-authored explanation. Neither ever carries
    /// tenant-authored content.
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
    identity_projected_request(body, "AIPerfSweep")
}

/// Build the rejection from one exit-code-2 payload, falling back to a fixed
/// generic summary when `stdout` is absent or fails the closed schema's
/// strict parse — exactly like the AIPerfJob validator's equivalent fallback.
fn rejected_from_stdout(stdout: &[u8], message: &str) -> SweepValidationError {
    let (diagnostics, truncated): (Vec<RejectionDiagnostic>, bool) =
        parse_kube_config_rejection(stdout, MAX_RESPONSE_BYTES).unwrap_or_default();
    let summary = if diagnostics.is_empty() {
        "sweep: invalid".to_owned()
    } else {
        summarize_kube_config_rejection_diagnostics(&diagnostics, truncated)
    };
    SweepValidationError::Rejected {
        message: message.to_owned(),
        summary,
        diagnostics,
    }
}

/// Validate one admitted AIPerfSweep through the installed native binary.
///
/// Runs the private `--kube-validate-sweep` role with no network or cluster
/// access. `body` is serialized as supplied by the admission review; this
/// function never inspects or transforms `spec.benchmark`/`spec.sweep`.
///
/// # Errors
///
/// [`SweepValidationError::Rejected`] on rejection,
/// [`SweepValidationError::Protocol`] on a malformed response, or
/// [`SweepValidationError::Transport`] if the role could not run.
pub async fn validate_admitted_sweep(
    body: &Value,
    clock: &EngineClock,
    native_binary: Option<&Path>,
    timeout_seconds: f64,
) -> Result<(), SweepValidationError> {
    let request_body = validation_request(body).map_err(SweepValidationError::Protocol)?;
    let request = serde_json::to_vec(&request_body).map_err(|error| {
        SweepValidationError::Protocol(format!("validation request is not serializable: {error}"))
    })?;
    if request.len() > MAX_REQUEST_BYTES {
        return Err(SweepValidationError::Rejected {
            message: "admitted AIPerfSweep exceeds native validation limit".to_owned(),
            summary: "sweep: too_large".to_owned(),
            diagnostics: Vec::new(),
        });
    }
    let binary = match native_binary {
        Some(binary) => binary.to_path_buf(),
        None => resolve_native_binary(None)
            .map_err(|error| SweepValidationError::Transport(error.to_string()))?,
    };
    let outcome = match run_bounded_native_role(
        clock,
        &binary,
        &["--kube-validate-sweep"],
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
            return Err(SweepValidationError::Protocol(
                "native sweep validation response exceeded its byte limit".to_owned(),
            ));
        }
        Err(NativeRoleError::Transport(error)) => {
            return Err(SweepValidationError::Transport(error));
        }
    };
    if outcome.return_code == 0 {
        // Exit 0 is only a verdict together with an acknowledgement bound to this
        // exact request (schema version, source digest and the sweep's identity),
        // exactly as the create handler requires: a drifted or misdirected child
        // must not be read as "valid".
        return verify_sweep_materialization_ack(&outcome.stdout, &request, &request_body)
            .map(drop)
            .map_err(|mismatch| {
                SweepValidationError::Protocol(format!(
                    "native sweep validation acknowledgement violated its contract: {mismatch}"
                ))
            });
    }
    if is_capped_allocation_abort(outcome.return_code, &outcome.stderr) {
        // A deterministic abort from an allocation not stopped by earlier
        // fuel guards would recur on every retry, so it is a permanent
        // rejection, never a transport failure the operator would retry forever.
        return Err(SweepValidationError::Rejected {
            message: "native AIPerfSweep validator aborted while expanding Config-v2 templates"
                .to_owned(),
            summary: "sweep: too_large".to_owned(),
            diagnostics: Vec::new(),
        });
    }
    if outcome.return_code == 2 {
        return Err(rejected_from_stdout(
            &outcome.stdout,
            "native Config-v2 or sweep-plan validation rejected the admitted AIPerfSweep",
        ));
    }
    let diagnostics = aiperf_core::model::exchange::redact::redact_error_detail(
        String::from_utf8_lossy(&outcome.stderr).trim(),
    );
    let message = if diagnostics.is_empty() {
        format!(
            "native AIPerfSweep validator exited with code {}",
            outcome.return_code
        )
    } else {
        format!(
            "native AIPerfSweep validator exited with code {}: {diagnostics}",
            outcome.return_code
        )
    };
    Err(SweepValidationError::Transport(message))
}
