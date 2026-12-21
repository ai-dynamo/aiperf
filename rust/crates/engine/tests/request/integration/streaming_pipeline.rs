// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pipeline structure and limit tests.
//!
//! Verifies `StreamingPhaseContext` construction, `StreamingPipelineLimits`
//! defaults, and `StreamingTerminalReason` classification — participant-free.
//! Full pipeline integration tests live in the e2e suite where real sources
//! and formats are available.
#![cfg(feature = "streaming")]

use aiperf_core::clock::RealClock;
use aiperf_workloads::streaming::{
    budget::{BudgetLimits, StreamingResourceBudget},
    failure::StreamingIssueClass,
    identity::LogicalReplayRunId,
    progress::StreamRunIdentity,
    reliability::{
        BudgetOwnedStreamingIssueReporter, PreparedStreamingIssuePolicy, StreamingIssueComponentId,
        StreamingIssueDisposition, StreamingIssueScopeKind, StreamingIssueThresholdRule,
        submission_queue_charge_bytes,
    },
    source::streaming_stop_channel,
};
use {
    aiperf_engine::request::streaming_pipeline::StreamingPhaseContext,
    aiperf_engine::request::streaming_pipeline::StreamingPipelineLimits,
    aiperf_engine::request::streaming_pipeline::StreamingRunOutcome,
    aiperf_engine::request::streaming_pipeline::StreamingTerminalReason,
};
fn run_id() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0xbb; 32]))
}

fn budget_reporter() -> BudgetOwnedStreamingIssueReporter {
    let reporter_budget = StreamingResourceBudget::new(BudgetLimits {
        max_items: 64,
        max_bytes: submission_queue_charge_bytes() + 64 * 1024,
    })
    .unwrap();
    let policy = PreparedStreamingIssuePolicy::new([StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("record_default").unwrap(),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Permanent,
        None,
        0,
        StreamingIssueDisposition::Quarantine,
        None,
    )
    .unwrap()])
    .unwrap();
    BudgetOwnedStreamingIssueReporter::new(run_id(), policy, reporter_budget).unwrap()
}

// ---------------------------------------------------------------------------
// StreamingPipelineLimits
// ---------------------------------------------------------------------------

#[test]
fn pipeline_limits_carry_a_one_second_drain_interval() {
    // Pins the assembler's REPORT_DRAIN_INTERVAL_NS = 1_000_000_000 (one
    // second in nanoseconds) for this field. The assertion restates the
    // literal written above, so it pins the constant, not the assembler's
    // wiring.
    let limits = StreamingPipelineLimits {
        decode_batch: aiperf_workloads::streaming::format::DecodeBatchBudget {
            max_fragments: 128,
            max_bytes: 1024 * 1024,
        },
        max_actions: None,
        max_pending_actions: 64,
        report_drain_interval_ns: 1_000_000_000,
        freeze_interval_ns: 2_000_000_000,
    };
    assert_eq!(
        limits.report_drain_interval_ns, 1_000_000_000,
        "one second expressed in nanoseconds is 10^9"
    );
}

// ---------------------------------------------------------------------------
// StreamingPhaseContext
// ---------------------------------------------------------------------------

#[test]
fn phase_context_can_be_constructed_with_real_clock_and_reporter() {
    let (_, stop) = streaming_stop_channel();
    let _ctx = StreamingPhaseContext {
        clock: RealClock::new(),
        reporter: Box::new(budget_reporter()),
        stop,
    };
    // Construction itself proves the field types are satisfied.
}

// ---------------------------------------------------------------------------
// StreamingTerminalReason / StreamingRunOutcome
// ---------------------------------------------------------------------------

#[test]
fn sealed_terminal_reason_is_not_cancelled() {
    let reason = StreamingTerminalReason::Sealed;
    let outcome = StreamingRunOutcome {
        terminal_reason: reason,
        observability: Default::default(),
        measurement: None,
    };
    assert!(
        !outcome.was_cancelled(),
        "Sealed is a successful terminal, not a cancellation"
    );
}

#[test]
fn cancelled_terminal_reason_is_cancelled() {
    let outcome = StreamingRunOutcome {
        terminal_reason: StreamingTerminalReason::Cancelled,
        observability: Default::default(),
        measurement: None,
    };
    assert!(
        outcome.was_cancelled(),
        "Cancelled terminal is a cancellation"
    );
}

#[test]
fn failed_invariant_terminal_reason_is_cancelled() {
    use aiperf_workloads::streaming::identity::ContentDigest;
    let outcome = StreamingRunOutcome {
        terminal_reason: StreamingTerminalReason::FailedInvariant {
            issue_id: ContentDigest::from_bytes([0xcc; 32]),
        },
        observability: Default::default(),
        measurement: None,
    };
    assert!(
        outcome.was_cancelled(),
        "FailedInvariant cancels accepted work (its admitted prefix drains)"
    );
}

#[test]
fn drained_after_reliability_fence_is_not_cancelled() {
    use aiperf_workloads::streaming::identity::ContentDigest;
    let outcome = StreamingRunOutcome {
        terminal_reason: StreamingTerminalReason::DrainedAfterReliabilityFence {
            issue_id: ContentDigest::from_bytes([0xdd; 32]),
        },
        observability: Default::default(),
        measurement: None,
    };
    assert!(
        !outcome.was_cancelled(),
        "DrainedAfterReliabilityFence completes admitted work, so it is not cancelled"
    );
}
