// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Docker label keys shared by the provider and its sweepers, and the fixed
//! per-class failure labels of one bounded Docker CLI call.

use super::EvalExecutionError;

/// The run-label key swept at teardown and resume.
pub const RUN_LABEL: &str = "aiperf.agent.environment.run";

/// The fatal refusal when the OS CSPRNG cannot mint the incarnation of a
/// Docker resource name or ownership label.
///
/// Forced same-name removal, compensating `rm --force`, trial cleanup and
/// Compose label selection all act on these names, so their uniqueness never
/// falls back to a pid, sequence, clock or configuration coordinate. Callers
/// return this before any provider effect; the content-free class phrase is
/// the whole diagnostic.
pub fn resource_entropy_refusal(
    _: aiperf_core::rng::os_entropy::OsEntropyError,
) -> EvalExecutionError {
    EvalExecutionError::UnsupportedEnforcement("OS entropy for isolated Docker resource names")
}

/// Fixed redacted diagnostic labels for one bounded host Docker CLI
/// boundary: one static label per failure class, so a timed-out call can
/// never wear the same string as a nonzero exit, an oversized output, or a
/// spawn/reap failure.
///
/// Docker's own stderr is never echoed — it can quote the private material
/// the call carried — so the class phrase is the whole diagnostic. Every
/// label is a closed-set static string composed at compile time by
/// `bounded_docker_labels!`; nothing the daemon or the child wrote can
/// reach the error value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundedDockerLabels {
    /// The unqualified boundary label, for seams that also report conditions
    /// outside the bounded call itself (budget, parse, admission refusals).
    pub base: &'static str,
    /// The call could not start or finish within its deadline, including a
    /// deadline that was already exhausted before the call.
    pub timeout: &'static str,
    /// The bounded command exited with a non-success status. Signal
    /// termination (for example the deadline's own SIGKILL racing a pipe
    /// read) wears this label too: the child did not exit successfully.
    pub nonzero_exit: &'static str,
    /// The call's output exceeded its byte cap.
    pub output_bound: &'static str,
    /// The bounded child could not be spawned, read, or reaped. The pump's
    /// remaining host-side machinery failures (pipe setup, status and pipe
    /// reads, the unreaped-after-kill uncertainty envelope, the in-practice
    /// unreachable output-sink write) sit in this same class.
    pub spawn: &'static str,
}

impl BoundedDockerLabels {
    /// Collapses one bounded-call outcome into the boundary's result: a
    /// successful exit yields the bounded output, and every failure wears
    /// its own class's fixed label. Every pump failure that is neither a
    /// deadline nor an output bound is host-side child machinery: spawn,
    /// pipe setup, reads, or the final reap.
    pub fn finish(
        &self,
        outcome: Result<std::process::ExitStatus, EvalExecutionError>,
        output: Vec<u8>,
    ) -> Result<Vec<u8>, EvalExecutionError> {
        match outcome {
            Ok(status) if status.success() => Ok(output),
            Ok(_) => Err(EvalExecutionError::UnsupportedEnforcement(
                self.nonzero_exit,
            )),
            // Operator shutdown is never a boundary failure class: keep the
            // typed cancellation so the pool maps it to E-STOP.
            Err(EvalExecutionError::Cancelled) => Err(EvalExecutionError::Cancelled),
            Err(EvalExecutionError::Timeout { .. }) => {
                Err(EvalExecutionError::UnsupportedEnforcement(self.timeout))
            }
            Err(EvalExecutionError::BoundedOutputTooLarge) => Err(
                EvalExecutionError::UnsupportedEnforcement(self.output_bound),
            ),
            Err(_) => Err(EvalExecutionError::UnsupportedEnforcement(self.spawn)),
        }
    }
}

/// Builds the [`BoundedDockerLabels`] for one bounded Docker CLI boundary
/// from its fixed base label, composing each failure-class label at compile
/// time so the full strings stay static and content-free.
#[macro_export]
macro_rules! bounded_docker_labels {
    ($base:literal) => {
        $crate::execution::contracts::BoundedDockerLabels {
            base: $base,
            timeout: concat!($base, " timed out"),
            nonzero_exit: concat!($base, " exited nonzero"),
            output_bound: concat!($base, " exceeded its output bound"),
            spawn: concat!($base, " could not be spawned, read, or reaped"),
        }
    };
}
