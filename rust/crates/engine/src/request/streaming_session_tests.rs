// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Streaming session budget classification before a request is admitted.

use super::*;
use crate::request::streaming_session_lifecycle::StreamingSessionLifecycle;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use {
    aiperf_workloads::streaming::budget::BudgetLimits,
    aiperf_workloads::streaming::budget::StreamingResourceBudget,
    aiperf_workloads::streaming::identity::StableActionId,
    aiperf_workloads::streaming::identity::StableSessionKey,
};

fn budget(items: usize) -> StreamingResourceBudget {
    StreamingResourceBudget::new(BudgetLimits {
        max_items: items,
        max_bytes: 1 << 20,
    })
    .unwrap()
}

#[test]
fn flat_session_budget_errors_keep_item_byte_and_permanent_classification() {
    use {
        aiperf_workloads::streaming::action::ActionExecutionError,
        aiperf_workloads::streaming::unit::StateBudgetFailureCode,
    };
    let clock: Rc<dyn Clock> = aiperf_core::clock::test_util::frozen_clock::FrozenClock::new();
    assert!(!clock.is_virtual());
    let (_, executor) = composition(
        clock,
        Rc::new(ObservedPool::default()),
        ConnectionReuseStrategy::StickyUserSessions,
        "http://127.0.0.1:8000/",
    );
    let make_owner = |budget| StreamingSessionLifecycle::new(executor.clone(), budget);
    let session = StableSessionKey::from_bytes([1; 32]);
    let action = StableActionId::from_bytes([2; 32]);
    let assert_error = |owner: Rc<StreamingSessionLifecycle>, expected| {
        let actual = owner
            .begin(session, action)
            .err()
            .expect("budget must refuse lease");
        assert_eq!(actual, ActionExecutionError::state_budget(expected));
        assert_eq!(owner.retained_sessions(), 0);
    };
    let items = budget(1);
    let item_charge = items.try_acquire(1, 0).unwrap();
    assert_error(
        make_owner(items.clone()),
        StateBudgetFailureCode::ItemCapacity,
    );
    drop(item_charge);
    let bytes = StreamingResourceBudget::new(BudgetLimits {
        max_items: 4,
        max_bytes: 1024,
    })
    .unwrap();
    let byte_charge = bytes.try_acquire(0, 1024).unwrap();
    assert_error(
        make_owner(bytes.clone()),
        StateBudgetFailureCode::ByteCapacity,
    );
    drop(byte_charge);
    let too_small = StreamingResourceBudget::new(BudgetLimits {
        max_items: 4,
        max_bytes: 1,
    })
    .unwrap();
    assert_error(make_owner(too_small), StateBudgetFailureCode::ByteCapacity);
    let closed = budget(1);
    closed.close();
    assert_error(make_owner(closed), StateBudgetFailureCode::PermanentError);
    assert_eq!(items.snapshot().used_items, 0);
    assert_eq!(bytes.snapshot().used_bytes, 0);
}
