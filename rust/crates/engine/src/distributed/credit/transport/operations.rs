// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ping obligations retained independently of the dispatcher's mutable borrow.
//!
//! A missing admitted budget is deliberately unbounded: storage is proportional
//! to unanswered operations and waiting producers, not a total flow-bound claim.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::Clock;
use aiperf_core::model::distributed::credit_flow::OperationBudget;
use aiperf_workloads::routing::ids::Tick;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::CreditTransportError;

#[derive(Default)]
pub(super) struct PingOperations {
    groups: RefCell<BTreeMap<u32, GroupOperations>>,
}

struct GroupOperations {
    budget: Option<u32>,
    capacity: Option<Arc<Semaphore>>,
    last_tick: Option<Tick>,
    reserved: usize,
    waiters: usize,
    submitted: BTreeMap<Tick, Option<OwnedSemaphorePermit>>,
}

fn invalid(message: &str) -> CreditTransportError {
    CreditTransportError::Io(message.into())
}

impl PingOperations {
    pub(super) async fn reserve(
        self: Rc<Self>,
        group: u32,
        budget: Option<OperationBudget>,
        clock: Rc<dyn Clock>,
    ) -> Result<PingReservation, CreditTransportError> {
        if let Some(budget) = budget {
            budget
                .validate()
                .map_err(|error| invalid(&error.to_string()))?;
        }
        let budget = budget.map(|budget| budget.ping);
        let count = usize::try_from(budget.unwrap_or(0))
            .map_err(|_| invalid("ping operation capacity exceeds host range"))?;
        if count > Semaphore::MAX_PERMITS {
            return Err(invalid("ping operation capacity exceeds semaphore range"));
        }
        let capacity = {
            let mut groups = self.groups.borrow_mut();
            let state = groups.entry(group).or_insert_with(|| GroupOperations {
                budget,
                capacity: budget.map(|_| Arc::new(Semaphore::new(count))),
                last_tick: None,
                reserved: 0,
                waiters: 0,
                submitted: BTreeMap::new(),
            });
            if state.budget != budget {
                return Err(invalid("admitted ping operation budget changed"));
            }
            state.waiters += 1;
            state.capacity.clone()
        };
        let waiter = PingWaiter {
            operations: self.clone(),
            group,
        };
        let capacity = match capacity {
            Some(capacity) => Some(
                capacity
                    .acquire_owned()
                    .await
                    .map_err(|_| invalid("ping operation capacity closed"))?,
            ),
            None => None,
        };
        if let Some(state) = self.groups.borrow_mut().get_mut(&group) {
            state.reserved += 1;
        }
        let mut reservation = PingReservation {
            operations: self.clone(),
            group,
            at: Tick(0),
            capacity,
            submitted: false,
        };
        loop {
            let at = Tick(clock.now_ns().max(0) as u64);
            let remaining = {
                let mut groups = self.groups.borrow_mut();
                let state = groups
                    .get_mut(&group)
                    .ok_or_else(|| invalid("ping operation owner disappeared"))?;
                match state.last_tick {
                    Some(last) if at <= last => {
                        // This is a wait deadline, never a fabricated wire tick.
                        // Re-read the injected clock after waking before acceptance.
                        let next = i64::try_from(last.0)
                            .ok()
                            .and_then(|last| last.checked_add(1))
                            .ok_or_else(|| invalid("ping clock exhausted"))?;
                        Some(next.saturating_sub(clock.now_ns()).max(1))
                    }
                    _ => {
                        state.last_tick = Some(at);
                        None
                    }
                }
            };
            match remaining {
                Some(remaining) => clock.clone().sleep(remaining).await,
                None => {
                    reservation.at = at;
                    drop(waiter);
                    return Ok(reservation);
                }
            }
        }
    }

    pub(super) fn complete(&self, group: u32, ping_at: Tick) -> bool {
        self.groups
            .borrow_mut()
            .get_mut(&group)
            .and_then(|state| state.submitted.remove(&ping_at))
            .is_some()
    }

    #[cfg(test)]
    fn census(&self, group: u32) -> (usize, usize, usize) {
        self.groups.borrow().get(&group).map_or((0, 0, 0), |state| {
            (state.reserved, state.submitted.len(), state.waiters)
        })
    }
}

struct PingWaiter {
    operations: Rc<PingOperations>,
    group: u32,
}

impl Drop for PingWaiter {
    fn drop(&mut self) {
        if let Some(state) = self.operations.groups.borrow_mut().get_mut(&self.group) {
            state.waiters -= 1;
        }
    }
}

pub(super) struct PingReservation {
    operations: Rc<PingOperations>,
    group: u32,
    at: Tick,
    capacity: Option<OwnedSemaphorePermit>,
    submitted: bool,
}

impl PingReservation {
    pub(super) fn group(&self) -> u32 {
        self.group
    }

    pub(super) fn at(&self) -> Tick {
        self.at
    }

    pub(super) fn submit(mut self, owner: &Rc<PingOperations>) -> Result<(), CreditTransportError> {
        if !Rc::ptr_eq(&self.operations, owner) {
            return Err(invalid("ping permit belongs to another dispatcher"));
        }
        let mut groups = self.operations.groups.borrow_mut();
        let state = groups
            .get_mut(&self.group)
            .ok_or_else(|| invalid("ping operation owner disappeared"))?;
        if state.submitted.contains_key(&self.at) {
            return Err(invalid("ping operation identity reused"));
        }
        state.submitted.insert(self.at, self.capacity.take());
        state.reserved -= 1;
        self.submitted = true;
        Ok(())
    }
}

impl Drop for PingReservation {
    fn drop(&mut self) {
        if !self.submitted
            && let Some(state) = self.operations.groups.borrow_mut().get_mut(&self.group)
        {
            state.reserved -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;
    use futures::FutureExt;

    fn budget(ping: u32) -> Option<OperationBudget> {
        Some(OperationBudget { ping })
    }

    #[tokio::test(flavor = "current_thread")]
    async fn full_capacity_waits_until_exact_peer_and_ping_receipt() {
        let operations = Rc::new(PingOperations::default());
        let clock = Rc::new(SimClock::new());
        let first = operations
            .clone()
            .reserve(0, budget(1), clock.clone())
            .await
            .unwrap();
        let at = first.at();
        first.submit(&operations).unwrap();
        clock.advance_to(1);
        let mut second = Box::pin(operations.clone().reserve(0, budget(1), clock));
        assert!(second.as_mut().now_or_never().is_none());
        assert_eq!(operations.census(0), (0, 1, 1));
        assert!(!operations.complete(1, at));
        assert!(!operations.complete(0, Tick(at.0 + 1)));
        assert!(second.as_mut().now_or_never().is_none());
        assert!(operations.complete(0, at));
        assert!(!operations.complete(0, at));
        let second = second.await.unwrap();
        assert_eq!(operations.census(0), (1, 0, 0));
        drop(second);
        assert_eq!(operations.census(0), (0, 0, 0));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn reservation_and_waiter_drop_release_only_their_own_resources() {
        let operations = Rc::new(PingOperations::default());
        let clock = Rc::new(SimClock::new());
        let first = operations
            .clone()
            .reserve(0, budget(1), clock.clone())
            .await
            .unwrap();
        let mut waiter = Box::pin(operations.clone().reserve(0, budget(1), clock.clone()));
        assert!(waiter.as_mut().now_or_never().is_none());
        assert_eq!(operations.census(0), (1, 0, 1));
        drop(waiter);
        assert_eq!(operations.census(0), (1, 0, 0));
        drop(first);
        assert_eq!(operations.census(0), (0, 0, 0));
        clock.advance_to(1);
        let next = operations
            .clone()
            .reserve(0, budget(1), clock)
            .await
            .unwrap();
        assert_eq!(next.at(), Tick(1));
        drop(next);
        assert_eq!(operations.census(0), (0, 0, 0));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn same_tick_waits_for_observed_clock_and_cancelled_tick_wait_drops_capacity() {
        let operations = Rc::new(PingOperations::default());
        let clock = Rc::new(SimClock::new());
        drop(
            operations
                .clone()
                .reserve(0, budget(2), clock.clone())
                .await
                .unwrap(),
        );
        let mut waiting = Box::pin(operations.clone().reserve(0, budget(2), clock.clone()));
        assert!(waiting.as_mut().now_or_never().is_none());
        assert_eq!(
            clock.now_ns(),
            0,
            "reservation cannot invent clock progress"
        );
        assert_eq!(operations.census(0), (1, 0, 1));
        drop(waiting);
        assert_eq!(operations.census(0), (0, 0, 0));
        let mut next = Box::pin(operations.clone().reserve(0, budget(2), clock.clone()));
        assert!(next.as_mut().now_or_never().is_none());
        clock.advance_to(7);
        let next = next.await.unwrap();
        assert_eq!(next.at(), Tick(7));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn no_budget_retains_all_unanswered_operations_without_claiming_a_fixed_bound() {
        let operations = Rc::new(PingOperations::default());
        let clock = Rc::new(SimClock::new());
        for tick in 0..128 {
            clock.advance_to(tick);
            operations
                .clone()
                .reserve(0, None, clock.clone())
                .await
                .unwrap()
                .submit(&operations)
                .unwrap();
        }
        assert_eq!(operations.census(0), (0, 128, 0));
        for tick in 0..128 {
            assert!(operations.complete(0, Tick(tick)));
        }
        assert_eq!(operations.census(0), (0, 0, 0));
    }

    struct ProbeSink {
        sent: Rc<RefCell<Vec<crate::distributed::credit::protocol::RoutedCreditCommand>>>,
        fail: bool,
        hold: bool,
    }

    #[async_trait::async_trait(?Send)]
    impl super::super::CreditCommandSink for ProbeSink {
        fn operation_budget(&self, _group: u32) -> Option<OperationBudget> {
            budget(1)
        }

        fn send_cursor(
            &mut self,
            command: crate::distributed::credit::protocol::RoutedCreditCommand,
        ) -> super::super::CreditSend {
            let sent = self.sent.clone();
            let fail = self.fail;
            let hold = self.hold;
            Box::pin(async move {
                sent.borrow_mut().push(command);
                if fail {
                    return Err(invalid("fixture ambiguous send failure"));
                }
                if hold {
                    std::future::pending::<()>().await;
                }
                Ok(())
            })
        }
    }

    fn dispatcher(
        clock: Rc<SimClock>,
        fail: bool,
        hold: bool,
    ) -> super::super::ControllerCreditDispatcher<ProbeSink> {
        use crate::distributed::credit::protocol::{
            WorkerGroupCreditEvent, WorkerGroupCreditFrame, worker_group_worker_id,
        };
        let router = crate::distributed::credit::router::ControllerCreditRouter::new(2, clock);
        let mut dispatcher = super::super::ControllerCreditDispatcher::new(
            router,
            ProbeSink {
                sent: Rc::default(),
                fail,
                hold,
            },
        );
        for group in 0..2 {
            dispatcher
                .apply_event(&WorkerGroupCreditFrame::new(
                    group,
                    0,
                    WorkerGroupCreditEvent::Connected {
                        worker: worker_group_worker_id(group),
                        worker_slots: 1,
                        at: Tick(0),
                    },
                ))
                .unwrap();
        }
        dispatcher
    }

    fn pong(group: u32, at: Tick) -> crate::distributed::credit::protocol::WorkerGroupCreditFrame {
        use crate::distributed::credit::protocol::{
            WorkerGroupCreditEvent, WorkerGroupCreditFrame, worker_group_worker_id,
        };
        WorkerGroupCreditFrame::new(
            group,
            1,
            WorkerGroupCreditEvent::Pong {
                worker: worker_group_worker_id(group),
                ping_at: at,
                at,
            },
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dispatcher_can_apply_events_while_owned_reservation_is_parked() {
        use crate::distributed::credit::protocol::{
            ControllerCreditCommand, WorkerGroupCreditEvent, worker_group_worker_id,
        };
        let clock = Rc::new(SimClock::new());
        let mut dispatcher = dispatcher(clock.clone(), false, false);
        let permit = dispatcher.reserve_ping(0).await.unwrap();
        dispatcher.submit_ping(permit).await.unwrap();
        let at = match dispatcher.sink.sent.borrow()[0].command {
            ControllerCreditCommand::Ping { at } => at,
            _ => panic!("expected ping"),
        };
        assert_eq!(at, Tick(0));
        let mut waiting = dispatcher.reserve_ping(0);
        assert!(waiting.as_mut().now_or_never().is_none());
        dispatcher.apply_event(&pong(1, at)).unwrap();
        assert!(waiting.as_mut().now_or_never().is_none());
        let mut wrong_worker = pong(0, at);
        if let WorkerGroupCreditEvent::Pong { worker, .. } = &mut wrong_worker.event {
            *worker = worker_group_worker_id(1);
        }
        assert!(dispatcher.apply_event(&wrong_worker).is_err());
        assert_eq!(dispatcher.pings.census(0), (0, 1, 1));
        dispatcher.apply_event(&pong(0, at)).unwrap();
        clock.advance_to(11);
        let permit = waiting.await.unwrap();
        dispatcher.submit_ping(permit).await.unwrap();
        assert!(matches!(
            dispatcher.sink.sent.borrow()[1].command,
            ControllerCreditCommand::Ping { at: Tick(11) }
        ));
        assert_eq!(dispatcher.pings.census(0), (0, 1, 0));
        dispatcher.apply_event(&pong(0, at)).unwrap();
        assert_eq!(
            dispatcher.pings.census(0),
            (0, 1, 0),
            "old receipt cannot settle the newer operation"
        );
        dispatcher.apply_event(&pong(0, Tick(11))).unwrap();
        assert_eq!(dispatcher.pings.census(0), (0, 0, 0));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn failed_or_cancelled_submissions_retain_operation_until_exact_pong() {
        for cancelled in [false, true] {
            let clock = Rc::new(SimClock::new());
            let mut dispatcher = dispatcher(clock.clone(), !cancelled, cancelled);
            let permit = dispatcher.reserve_ping(0).await.unwrap();
            if cancelled {
                let mut send = Box::pin(dispatcher.submit_ping(permit));
                assert!(send.as_mut().now_or_never().is_none());
                drop(send);
            } else {
                assert!(dispatcher.submit_ping(permit).await.is_err());
            }
            assert_eq!(dispatcher.pings.census(0), (0, 1, 0));
            clock.advance_to(1);
            let mut waiting = dispatcher.reserve_ping(0);
            assert!(waiting.as_mut().now_or_never().is_none());
            dispatcher.apply_event(&pong(0, Tick(0))).unwrap();
            drop(waiting.await.unwrap());
            assert_eq!(dispatcher.pings.census(0), (0, 0, 0));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_an_unsubmitted_dispatcher_permit_sends_nothing() {
        let clock = Rc::new(SimClock::new());
        let dispatcher = dispatcher(clock, false, false);
        drop(dispatcher.reserve_ping(0).await.unwrap());
        assert!(dispatcher.sink.sent.borrow().is_empty());
        assert_eq!(dispatcher.pings.census(0), (0, 0, 0));
        assert!(dispatcher.reserve_ping(2).await.is_err());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn changed_budget_and_cross_dispatcher_permits_are_rejected() {
        let operations = Rc::new(PingOperations::default());
        let clock = Rc::new(SimClock::new());
        let permit = operations
            .clone()
            .reserve(0, budget(1), clock.clone())
            .await
            .unwrap();
        let other = Rc::new(PingOperations::default());
        assert!(permit.submit(&other).is_err());
        assert_eq!(operations.census(0), (0, 0, 0));
        assert!(
            operations
                .clone()
                .reserve(0, budget(2), clock.clone())
                .await
                .is_err()
        );
        assert!(
            operations
                .clone()
                .reserve(0, None, clock.clone())
                .await
                .is_err()
        );
        assert!(
            operations
                .clone()
                .reserve(1, budget(0), clock)
                .await
                .is_err()
        );
    }
}
