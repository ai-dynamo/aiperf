// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed engine and client settlement authority into the native report freeze path.

use aiperf_core::model::exchange::dispatch::{ObservedRequestScalars, ReplayTerminalStatus};
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::metrics::observer_metadata::ReportObserver;
use aiperf_core::request_execution::dispatch::{
    OperationSettlement, PendingRequestReport, RequestReportError,
};
use aiperf_core::request_execution::measure::freeze_request_report;

// `super` is the `hosted` module in the library and the hosted harness module
// in the integration test that compiles this exact file; both name these.
use super::{ClientOutcome, RejectionCause, SimInstant, TerminalStatus};

/// Why AIPerf cancelled a request. Defined here because this file is also
/// compiled as a module of the integration harness, which has no executor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelReason {
    /// The phase's configured cancellation deadline elapsed.
    Configured,
    /// The workload, the host, or teardown withdrew the request.
    Workload,
}

/// Failure to freeze engine authority into the native report lifecycle.
#[derive(Debug, thiserror::Error)]
pub enum TerminalFreezeError {
    /// Successful and canceled terminals cannot carry rejection authority.
    #[error("terminal {status:?} contradicts rejection cause {cause:?}")]
    InvalidTerminal {
        status: TerminalStatus,
        cause: RejectionCause,
    },
    /// The text policy must agree with the engine's typed rejection cause.
    #[error(
        "engine terminal control mismatch: typed context_overflow={expected}, policy context_overflow={actual}"
    )]
    ControlMismatch { expected: bool, actual: bool },
    /// The existing native report lifecycle rejected the freeze.
    #[error(transparent)]
    Report(#[from] RequestReportError),
}

/// Freeze control on *every* terminal, including successful and canceled ones.
/// The passive reactor will supply the already-validated engine terminal here;
/// no engine diagnostic text becomes request-error or classification authority.
pub fn freeze_terminal(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
    status: TerminalStatus,
    cause: Option<RejectionCause>,
    cancel_reason: Option<CancelReason>,
    at: SimInstant,
) -> Result<Option<ObservedRequestScalars>, TerminalFreezeError> {
    if let Some(cause) = cause
        && matches!(status, TerminalStatus::Completed | TerminalStatus::Canceled)
    {
        return Err(TerminalFreezeError::InvalidTerminal { status, cause });
    }
    let terminal = match status {
        TerminalStatus::Completed => ReplayTerminalStatus::Completed,
        TerminalStatus::Rejected => ReplayTerminalStatus::Rejected,
        TerminalStatus::Canceled => match cancel_reason {
            Some(CancelReason::Workload) => ReplayTerminalStatus::Canceled,
            // The shared request contract normalizes configured cancellation
            // to Failed/499; the engine ledger retains its physical Canceled.
            Some(CancelReason::Configured) | None => ReplayTerminalStatus::Failed,
        },
        TerminalStatus::Failed => ReplayTerminalStatus::Failed,
    };
    let error = match status {
        TerminalStatus::Completed => None,
        // Retain the diagnostic selected by the same typed reason that
        // determines normalized settlement, never by engine diagnostic text.
        TerminalStatus::Canceled => match cancel_reason {
            Some(CancelReason::Configured) | None => {
                Some(ErrorDetails::cancelled("simulated engine cancellation"))
            }
            Some(CancelReason::Workload) => None,
        },
        TerminalStatus::Rejected | TerminalStatus::Failed => {
            let message = if cause == Some(RejectionCause::ContextOverflow) {
                "maximum context length exceeded"
            } else if cause == Some(RejectionCause::KvCapacity) {
                "simulated engine KV capacity exhausted"
            } else if cause.is_some() {
                // Also compiled by the downstream stand-in harness, where the
                // non-exhaustive cause can gain variants. Do not mislabel one.
                return Err(RequestReportError::InvalidLifecycle.into());
            } else if status == TerminalStatus::Rejected {
                "simulated engine rejected request"
            } else {
                "simulated engine failed request"
            };
            Some(ErrorDetails::other(message))
        }
    };
    freeze_native(
        observer,
        report,
        terminal,
        error,
        cause == Some(RejectionCause::ContextOverflow),
        at,
    )
}

/// Freeze a client-only attempt without fabricating engine status, rejection
/// authority or echo. Diagnostics are fixed by this closed classification.
pub fn freeze_client_outcome(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
    outcome: ClientOutcome,
    cancel_reason: Option<CancelReason>,
    at: SimInstant,
) -> Result<Option<ObservedRequestScalars>, TerminalFreezeError> {
    let (terminal, error) = match (outcome, cancel_reason) {
        (ClientOutcome::Canceled, Some(CancelReason::Workload)) => {
            (ReplayTerminalStatus::Canceled, None)
        }
        (ClientOutcome::Canceled, Some(CancelReason::Configured)) => (
            ReplayTerminalStatus::Failed,
            Some(ErrorDetails::cancelled(
                "simulated client cancellation before engine arrival",
            )),
        ),
        (ClientOutcome::Canceled, None) => return Err(RequestReportError::InvalidLifecycle.into()),
        (ClientOutcome::Failed, _) => (
            ReplayTerminalStatus::Failed,
            Some(ErrorDetails::other(
                "simulated client transport failed before engine arrival",
            )),
        ),
    };
    freeze_native(observer, report, terminal, error, false, at)
}

fn freeze_native(
    observer: &(impl ReportObserver + ?Sized),
    report: &mut PendingRequestReport,
    terminal: ReplayTerminalStatus,
    error: Option<ErrorDetails>,
    expected: bool,
    at: SimInstant,
) -> Result<Option<ObservedRequestScalars>, TerminalFreezeError> {
    report.freeze_control(error.as_ref())?;
    let actual = report
        .control
        .ok_or(RequestReportError::InvalidLifecycle)?
        .context_overflow;
    if actual != expected {
        // Retain a failed lifecycle even if a caller mistakenly retries report
        // completion after receiving the more specific mismatch diagnostic.
        report.latch_report_error(RequestReportError::InvalidLifecycle);
        return Err(TerminalFreezeError::ControlMismatch { expected, actual });
    }
    report.error_details = error;
    Ok(freeze_request_report(
        observer,
        report,
        OperationSettlement {
            terminal,
            at_ns: at.as_nanos(),
        },
    )?)
}
