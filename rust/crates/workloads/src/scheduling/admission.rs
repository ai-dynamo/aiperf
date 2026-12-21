// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-agent paired allowance stamps at actual backend admission.

use std::{cell::Cell, rc::Rc};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics;
use aiperf_core::model::exchange::dispatch::ObservedLoadReport;
use aiperf_core::model::exchange::dispatch::ObservedRoundTripMetrics;
use aiperf_core::model::exchange::dispatch::ObservedSpecDecodeAcceptance;
use aiperf_core::model::exchange::dispatch::ObservedTokenKind;
use aiperf_core::model::exchange::dispatch::ObservedTransportRoute;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use uuid::Uuid;

#[derive(Default)]
pub struct AgentTurnContext {
    pub retry_of: Option<Uuid>,
    pub allowance_admission: Option<AllowanceAdmission>,
    /// The trial's persistence-provenance scope and this turn's registered
    /// logical call. The issued request's record UUID is bound at issuance —
    /// before settlement — so a request row retained at begin stays proven
    /// however the call settles (failure, abort, or superseding retry).
    pub persistence_binding: Option<(
        aiperf_core::model::exchange::redact::PersistenceSecrets,
        u32,
    )>,
}

#[derive(Clone)]
pub struct AllowanceAdmission {
    pub clock: Rc<dyn Clock>,
    pub stamp: Rc<Cell<Option<i64>>>,
}

pub struct AdmissionObserver<'a> {
    pub inner: &'a dyn RequestObserver,
    pub allowance: &'a AllowanceAdmission,
}

macro_rules! forward {
    ($($name:ident($($argument:ident: $kind:ty),*);)*) => {
        $(fn $name(&self, $($argument: $kind),*) { self.inner.$name($($argument),*); })*
    };
}

impl RequestObserver for AdmissionObserver<'_> {
    fn on_admit(&self, uuid: Uuid, admit_ns: i64, reused_input_tokens: usize) {
        self.allowance
            .stamp
            .set(Some(self.allowance.clock.now_ns()));
        self.inner.on_admit(uuid, admit_ns, reused_input_tokens);
    }

    forward! {
        on_arrival(uuid: Uuid, arrival_ns: i64, input_length: usize, requested_output_length: usize);
        on_token(uuid: Uuid, at_ns: i64);
        on_classified_token(uuid: Uuid, at_ns: i64, kind: ObservedTokenKind);
        on_output_tokens(uuid: Uuid, at_ns: i64, tokens: u64);
        on_empty_content_frame(uuid: Uuid, at_ns: i64);
        on_usage(uuid: Uuid, usage: ObservedUsage);
        on_server_token_count(uuid: Uuid);
        on_spec_decode_acceptance(uuid: Uuid, acceptance: &ObservedSpecDecodeAcceptance);
        on_spec_decode_zero_step(uuid: Uuid);
        on_load_report(uuid: Uuid, report: &ObservedLoadReport);
        on_endpoint_metrics(uuid: Uuid, metrics: ObservedEndpointMetrics);
        on_token_eligibility(uuid: Uuid, input_token_eligible: bool, produces_tokens: bool);
        on_round_trip_metrics(uuid: Uuid, metrics: ObservedRoundTripMetrics);
        on_transport_route(uuid: Uuid, route: ObservedTransportRoute);
        on_visible_output_tokens(uuid: Uuid, output_tokens: Option<usize>, reasoning_tokens: Option<usize>);
        on_input_tokens(uuid: Uuid, input_tokens: Option<usize>);
        on_operation_settled(uuid: Uuid, terminal: ReplayTerminalStatus, original_start_ns: i64, original_end_ns: i64);
        on_response_settled(uuid: Uuid);
        on_terminal(uuid: Uuid, status: ReplayTerminalStatus);
        on_terminal_at(uuid: Uuid, status: ReplayTerminalStatus, at_ns: i64);
    }

    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.inner.is_response_settled(uuid)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use aiperf_core::clock::SimClock;

    use super::*;

    #[derive(Default)]
    struct OperationObserver {
        operations: RefCell<Vec<(Uuid, ReplayTerminalStatus, i64, i64)>>,
    }

    impl RequestObserver for OperationObserver {
        fn on_arrival(&self, _: Uuid, _: i64, _: usize, _: usize) {
            panic!("operation forwarding must not emit arrival");
        }

        fn on_admit(&self, _: Uuid, _: i64, _: usize) {
            panic!("operation forwarding must not emit admission");
        }

        fn on_token(&self, _: Uuid, _: i64) {
            panic!("operation forwarding must not emit tokens");
        }

        fn on_usage(&self, _: Uuid, _: ObservedUsage) {
            panic!("operation forwarding must not emit usage");
        }

        fn on_input_tokens(&self, _: Uuid, _: Option<usize>) {
            panic!("operation forwarding must not emit input counts");
        }

        fn on_visible_output_tokens(&self, _: Uuid, _: Option<usize>, _: Option<usize>) {
            panic!("operation forwarding must not emit output counts");
        }

        fn on_operation_settled(
            &self,
            uuid: Uuid,
            terminal: ReplayTerminalStatus,
            original_start_ns: i64,
            original_end_ns: i64,
        ) {
            self.operations
                .borrow_mut()
                .push((uuid, terminal, original_start_ns, original_end_ns));
        }

        fn on_response_settled(&self, _: Uuid) {
            panic!("operation forwarding must not settle response capture");
        }

        fn on_terminal(&self, _: Uuid, _: ReplayTerminalStatus) {
            panic!("operation forwarding must not emit native terminal");
        }
    }

    #[test]
    fn operation_settled_forwards_original_facts_without_admission_or_report_side_effects() {
        let clock = Rc::new(SimClock::new());
        clock.advance_to(50_000);
        let allowance = AllowanceAdmission {
            clock,
            stamp: Rc::new(Cell::new(None)),
        };
        let inner = OperationObserver::default();
        let observer = AdmissionObserver {
            inner: &inner,
            allowance: &allowance,
        };
        let operations = [
            (Uuid::from_u128(1), ReplayTerminalStatus::Completed, 0, 0),
            (
                Uuid::from_u128(2),
                ReplayTerminalStatus::Failed,
                7,
                i64::MAX,
            ),
            (Uuid::from_u128(3), ReplayTerminalStatus::Canceled, 9, 10),
            (Uuid::from_u128(4), ReplayTerminalStatus::Rejected, 0, 0),
        ];
        for stamp in [None, Some(123)] {
            allowance.stamp.set(stamp);
            inner.operations.borrow_mut().clear();
            for (uuid, terminal, start_ns, end_ns) in operations {
                observer.on_operation_settled(uuid, terminal, start_ns, end_ns);
                assert_eq!(allowance.stamp.get(), stamp);
            }
            assert_eq!(*inner.operations.borrow(), operations);
            assert!(!observer.is_response_settled(operations[0].0));
        }
    }
}
