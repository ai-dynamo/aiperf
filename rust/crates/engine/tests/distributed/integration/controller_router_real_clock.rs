// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real monotonic-clock router wiring proof.

use aiperf_core::clock::real_clock::RealClock;
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditCommand, RoutedCreditCommand, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
    worker_group_worker_id,
};
use aiperf_engine::distributed::credit::router::{
    ControllerCreditRouter, CreditEventOutcome, CreditPlacement, IssueCredit,
};
use aiperf_workloads::routing::ids::{CorrelationId, Tick};

fn connect(router: &mut ControllerCreditRouter, worker_group_id: u32) {
    let frame = WorkerGroupCreditFrame::new(
        worker_group_id,
        0,
        WorkerGroupCreditEvent::Connected {
            worker: worker_group_worker_id(worker_group_id),
            worker_slots: 4,
            at: Tick(0),
        },
    );
    frame.validate().expect("frame is self-consistent");
    assert_eq!(
        router.apply_event(&frame).expect("registers"),
        CreditEventOutcome::Registered
    );
}

fn issue(correlation: &str, turn_index: u32, is_final_turn: bool) -> IssueCredit {
    IssueCredit {
        cache_bust: None,
        x_correlation_id: CorrelationId::from(correlation),
        parent_correlation_id: None,
        conversation_index: 0,
        turn_index,
        is_final_turn,
        has_forks: false,
        dispatch_ordinal: u64::from(turn_index),
        phase_credit_index: u64::from(turn_index),
        no_request: false,
        agentic: None,
        graph_loop: None,
    }
}

fn dispatched(placement: CreditPlacement) -> RoutedCreditCommand {
    match placement {
        CreditPlacement::Dispatch(frame) => *frame,
        CreditPlacement::Deferred(_) => panic!("expected a dispatch, got a deferred return"),
    }
}

#[test]
fn the_real_clock_drives_ticks_without_a_simulated_source() {
    // The router reads time only through the injected Clock; this proves
    // the production wiring (RealClock) satisfies the same contract the
    // StepClock fixture stands in for.
    let mut router = ControllerCreditRouter::new(1, RealClock::new());
    connect(&mut router, 0);
    let frame = dispatched(router.route(&issue("session-a", 0, false)).unwrap());
    match frame.command {
        ControllerCreditCommand::Credit(dispatch) => {
            assert!(dispatch.dispatched_at > Tick(0));
        }
        other => panic!("expected a credit command, got {other:?}"),
    }
}
