// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `SessionCancel` construction semantics.

use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::cancel::SessionCancel;

#[test]
fn eval_construction() {
    let cancel = SessionCancel::eval();

    // Firing stop cancels neither abort nor anything else.
    let probe = CancelLatch::new();
    assert!(cancel.stop.fire(CancelSource::StopCondition));
    assert!(!cancel.abort.token().is_cancelled());
    assert!(!probe.token().is_cancelled());

    // Firing abort fires the stop child latch, cancelling stop.token().
    let cancel = SessionCancel::eval();
    assert!(cancel.abort.fire(CancelSource::Operator));
    assert!(cancel.abort.token().is_cancelled());
    assert!(cancel.stop.token().is_cancelled());
    assert_eq!(cancel.stop.source(), Some(CancelSource::Parent));
}

#[test]
fn profile_construction() {
    // Firing phase_stop cancels stop.token() and not abort.
    let phase_stop = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase_stop);
    assert!(phase_stop.fire(CancelSource::PhaseEnd));
    assert!(cancel.stop.token().is_cancelled());
    assert_eq!(cancel.stop.source(), Some(CancelSource::Parent));
    assert!(!cancel.abort.token().is_cancelled());

    // Firing abort cancels stop.token() through the cascade.
    let phase_stop = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase_stop);
    assert!(cancel.abort.fire(CancelSource::WallTime));
    assert!(cancel.stop.token().is_cancelled());
    assert_eq!(cancel.stop.source(), Some(CancelSource::Parent));
    assert!(!phase_stop.token().is_cancelled());

    // Firing stop cancels neither abort nor phase_stop.
    let phase_stop = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase_stop);
    assert!(cancel.stop.fire(CancelSource::StopCondition));
    assert!(!cancel.abort.token().is_cancelled());
    assert!(!phase_stop.token().is_cancelled());
}

#[test]
fn profile_stop_then_phase_stop_keeps_the_first_source() {
    let phase_stop = CancelLatch::new();
    let cancel = SessionCancel::profile(&phase_stop);
    assert!(cancel.stop.fire(CancelSource::Operator));
    assert!(phase_stop.fire(CancelSource::PhaseEnd));
    assert_eq!(cancel.stop.source(), Some(CancelSource::Operator));
    assert!(!cancel.abort.token().is_cancelled());
}
