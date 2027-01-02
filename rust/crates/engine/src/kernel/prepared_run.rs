// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The outcome and typed failure of one prepared run operation.

use aiperf_core::model::metrics::NativeReport;
use aiperf_core::model::report::report_output::ReportPairRunFacts;
use anyhow::Result;
use std::{collections::BTreeMap, fmt::Debug};

/// One-shot lifecycle acknowledgement after durable report persistence.
pub trait PreparedReportCommit: Debug {
    /// Acknowledge evaluator lifecycle completion after the authoritative
    /// native report has been atomically persisted.
    fn commit(self: Box<Self>) -> Result<()>;
}

/// Execution failure retained while real partial results are committed and exported.
#[derive(Clone, Debug, thiserror::Error)]
#[error("{message}")]
pub struct DeferredExecutionFailure {
    /// Bounded, redacted original execution cause, not a request-level failure.
    pub message: String,
}

impl DeferredExecutionFailure {
    pub const MAX_MESSAGE_BYTES: usize = 4096;
    pub const SECONDARY_MESSAGE_BYTES: usize = 1024;
    pub const SECONDARY_MARKER: &str = "; partial result finalization also failed: ";

    pub fn new(error: &anyhow::Error) -> Self {
        let mut failure = Self {
            message: format!("{error:#}"),
        };
        failure.sanitize();
        failure
    }

    pub fn sanitize(&mut self) {
        self.message = aiperf_core::model::exchange::redact::redact_diagnostic(&self.message);
        Self::bound_message(&mut self.message, Self::MAX_MESSAGE_BYTES);
    }

    pub fn bound_message(message: &mut String, max_bytes: usize) {
        if message.len() > max_bytes {
            let ellipsis = &"..."[..max_bytes.min(3)];
            let mut end = max_bytes - ellipsis.len();
            while !message.is_char_boundary(end) {
                end -= 1;
            }
            let mut bounded = String::with_capacity(max_bytes);
            bounded.push_str(&message[..end]);
            bounded.push_str(ellipsis);
            *message = bounded;
        }
    }

    pub fn with_secondary(&self, error: anyhow::Error) -> anyhow::Error {
        let mut primary = self.clone();
        primary.sanitize();
        let mut secondary = Self::new(&error);
        Self::bound_message(&mut secondary.message, Self::SECONDARY_MESSAGE_BYTES);
        // Reserve the complete marker and secondary cause before bounding the
        // primary: a full primary must not erase evidence of finalization failure.
        let primary_bytes =
            Self::MAX_MESSAGE_BYTES - Self::SECONDARY_MARKER.len() - secondary.message.len();
        Self::bound_message(&mut primary.message, primary_bytes);
        let mut message = String::with_capacity(
            primary.message.len() + Self::SECONDARY_MARKER.len() + secondary.message.len(),
        );
        message.push_str(&primary.message);
        message.push_str(Self::SECONDARY_MARKER);
        message.push_str(&secondary.message);
        // A teardown cancellation is secondary to the existing execution failure,
        // not a cancellation cause for the coordinator's typed terminal mapping.
        anyhow::Error::new(Self { message })
    }
}

/// Result returned after one prepared pair produces an authoritative report.
#[derive(Debug)]
pub struct PreparedRunOutcome {
    /// Uncommitted native-v2 report returned to the process coordinator.
    pub native_report: NativeReport,
    /// Runtime-normalized session bounds by authored phase index.
    pub resolved_sessions: BTreeMap<usize, u64>,
    /// Typed transport/workload facts joined during coordinator finalization.
    pub report_facts: ReportPairRunFacts,
    /// Terminal recorded-replay completeness, when this is a recorded run.
    pub recorded_replay_complete: Option<bool>,
    /// Additive transport/workload run metadata for the terminal response.
    pub run_metadata: BTreeMap<String, String>,
    /// Optional acknowledgement invoked only after the authoritative native
    /// report write and atomic rename succeed.
    pub report_commit: Option<Box<dyn PreparedReportCommit>>,
    /// Run-level failure that takes terminal effect only after report/export completion.
    pub deferred_execution_failure: Option<DeferredExecutionFailure>,
}
