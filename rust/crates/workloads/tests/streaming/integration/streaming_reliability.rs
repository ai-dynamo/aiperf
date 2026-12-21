// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Issue reporter and policy unit tests.
//!
//! Verifies `BudgetOwnedStreamingIssueReporter` construction and drain
//! behavior, `PreparedStreamingIssuePolicy` validation rules, and the
//! `StreamingIssueReporterHandle` forwarding contract — all participant-free.
use std::{cell::Cell, rc::Rc};

use aiperf_workloads::streaming::{
    budget::{BudgetLimits, StreamingResourceBudget},
    failure::{
        AcquisitionFailureCode, OrdinaryStreamingFailure, OrdinaryStreamingIssue,
        StreamSourceError, StreamingInputDomainIdentity, StreamingIssueClass,
        StreamingIssueOrderKey, StreamingIssueReportError, StreamingIssueReportStatus,
        StreamingIssueReporterEndpoint, StreamingIssueReporterHandle, StreamingIssueScope,
    },
    identity::{ContentDigest, ImmutableObjectIdentity, LogicalReplayRunId},
    progress::StreamRunIdentity,
    reliability::{
        BudgetOwnedStreamingIssueReporter, PreparedStreamingIssuePolicy, StreamingIssueComponentId,
        StreamingIssueDisposition, StreamingIssueReporter, StreamingIssueScopeKind,
        StreamingIssueThresholdRule, submission_queue_charge_bytes,
    },
    unit::SourcePosition,
};
use async_trait::async_trait;

fn run_id() -> StreamRunIdentity {
    StreamRunIdentity::new(LogicalReplayRunId::from_bytes([0xaa; 32]))
}

fn content_id(byte: u8) -> ContentDigest {
    ContentDigest::from_bytes([byte; 32])
}

fn minimal_budget() -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items: 64,
        max_bytes: submission_queue_charge_bytes() + 64 * 1024,
    })
    .expect("valid harness budget")
}

fn record_wildcard_rule() -> StreamingIssueThresholdRule {
    StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("record_default").expect("valid rule ID"),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Permanent,
        None,
        0,
        StreamingIssueDisposition::Quarantine,
        None,
    )
    .expect("valid record wildcard rule")
}

fn allow_all_policy() -> PreparedStreamingIssuePolicy {
    PreparedStreamingIssuePolicy::new([record_wildcard_rule()]).expect("valid allow-all policy")
}

fn budget_owned_reporter() -> BudgetOwnedStreamingIssueReporter {
    BudgetOwnedStreamingIssueReporter::new(run_id(), allow_all_policy(), minimal_budget())
        .expect("budget-owned reporter constructed")
}

// ---------------------------------------------------------------------------
// PreparedStreamingIssuePolicy
// ---------------------------------------------------------------------------

#[test]
fn policy_with_a_single_wildcard_rule_is_valid() {
    let result = PreparedStreamingIssuePolicy::new([record_wildcard_rule()]);
    assert!(result.is_ok(), "single wildcard rule is a valid policy");
}

#[test]
fn policy_with_duplicate_rule_ids_is_refused() {
    let duplicate = StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("record_default").expect("valid rule ID"),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Retryable,
        None,
        0,
        StreamingIssueDisposition::Retry,
        None,
    )
    .expect("valid rule");
    let result = PreparedStreamingIssuePolicy::new([record_wildcard_rule(), duplicate]);
    assert!(
        result.is_err(),
        "duplicate rule IDs must be refused to prevent ambiguous matching"
    );
}

#[test]
fn policy_with_exact_code_but_no_wildcard_fallback_is_refused() {
    // An exact (scope, class, code) triple requires a wildcard (scope, class) fallback.
    let exact_only = StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("exact_record").expect("valid rule ID"),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Permanent,
        Some(StreamingIssueComponentId::new("specific_error_code").expect("valid code ID")),
        0,
        StreamingIssueDisposition::Quarantine,
        None,
    )
    .expect("valid exact rule");
    let result = PreparedStreamingIssuePolicy::new([exact_only]);
    assert!(
        result.is_err(),
        "exact rule without wildcard fallback is refused"
    );
}

#[test]
fn policy_with_exact_code_and_wildcard_fallback_is_valid() {
    let exact = StreamingIssueThresholdRule::new(
        StreamingIssueComponentId::new("record_exact").expect("valid rule ID"),
        StreamingIssueScopeKind::Record,
        StreamingIssueClass::Permanent,
        Some(StreamingIssueComponentId::new("specific_error_code").expect("valid code ID")),
        0,
        StreamingIssueDisposition::Quarantine,
        None,
    )
    .expect("valid exact rule");
    let result = PreparedStreamingIssuePolicy::new([record_wildcard_rule(), exact]);
    assert!(
        result.is_ok(),
        "exact rule with a wildcard fallback for the same scope/class is valid"
    );
}

// ---------------------------------------------------------------------------
// BudgetOwnedStreamingIssueReporter
// ---------------------------------------------------------------------------

#[test]
fn reporter_constructs_with_zero_receipts() {
    let reporter = budget_owned_reporter();
    assert_eq!(reporter.retained_receipt_count(), 0);
}

#[test]
fn drain_reports_on_empty_queue_returns_ok() {
    let mut reporter = budget_owned_reporter();
    let result = reporter.drain_reports();
    assert!(result.is_ok(), "drain on empty queue is always ok");
}

#[test]
fn reporter_summary_is_empty_on_fresh_construction() {
    let reporter = budget_owned_reporter();
    let summary = reporter.summary().expect("summary ok on fresh reporter");
    assert_eq!(summary.total, 0, "fresh reporter has no accumulated issues");
    assert!(!summary.is_admission_fenced, "fresh reporter has no fence");
}

#[tokio::test]
async fn cloned_handle_forwards_a_report_to_the_original_endpoint() {
    #[derive(Debug)]
    struct CaptureSink(Rc<Cell<usize>>);

    #[async_trait(?Send)]
    impl StreamingIssueReporterEndpoint for CaptureSink {
        async fn report(
            &self,
            _issue: OrdinaryStreamingIssue,
        ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
            self.0.set(self.0.get() + 1);
            Ok(StreamingIssueReportStatus::Accepted)
        }
    }

    let counter = Rc::new(Cell::new(0usize));
    let handle = StreamingIssueReporterHandle::new(CaptureSink(Rc::clone(&counter)));
    let cloned = handle.clone();

    let input_domain = StreamingInputDomainIdentity::new(
        content_id(0x10),
        ImmutableObjectIdentity::from_bytes([0x11; 32]),
    );
    let failure = OrdinaryStreamingFailure::Source(StreamSourceError::acquisition(
        AcquisitionFailureCode::Read,
    ));
    let order = StreamingIssueOrderKey::input(
        input_domain.clone(),
        SourcePosition::new(1),
        0,
        content_id(0x30),
    );
    let issue = OrdinaryStreamingIssue::new(
        run_id(),
        StreamingIssueScope::Partition {
            input_domain,
            object: ImmutableObjectIdentity::from_bytes([0x12; 32]),
        },
        StreamingIssueClass::Retryable,
        content_id(0x20),
        order,
        failure,
    )
    .expect("valid ordinary partition issue");

    cloned.report(issue).await.expect("report accepted");
    assert_eq!(counter.get(), 1, "cloned handle forwards to the endpoint");
}
