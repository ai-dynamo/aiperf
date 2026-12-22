// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-only native session allowances, separate from trajectory measurement.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;

/// A session admission on its allowance clock, retaining an optional outer bound.
/// Working-only sessions retain this clock even when no wall bound exists.
#[derive(Clone)]
pub struct SessionAllowance {
    clock: Rc<dyn Clock>,
    started_ns: i64,
    inherited: Option<ClockDeadline>,
}

impl std::fmt::Debug for SessionAllowance {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SessionAllowance")
            .field("started_ns", &self.started_ns)
            .field("has_inherited_deadline", &self.inherited.is_some())
            .finish_non_exhaustive()
    }
}

impl SessionAllowance {
    /// Admit a session now without an outer wall bound.
    pub fn start(clock: Rc<dyn Clock>) -> Self {
        let started_ns = clock.now_ns();
        Self {
            clock,
            started_ns,
            inherited: None,
        }
    }

    /// Admit a session now under an existing bound, without restarting that bound.
    pub fn under(deadline: ClockDeadline) -> Self {
        let mut allowance = Self::start(deadline.clock().clone());
        allowance.inherited = Some(deadline);
        allowance
    }

    /// The exact allowance clock, never the trajectory measurement clock by inference.
    pub fn clock(&self) -> &Rc<dyn Clock> {
        &self.clock
    }

    pub fn from_started(clock: Rc<dyn Clock>, started_ns: i64) -> Self {
        Self {
            clock,
            started_ns,
            inherited: None,
        }
    }

    pub fn elapsed_ns(&self) -> u64 {
        self.clock.now_ns().saturating_sub(self.started_ns).max(0) as u64
    }

    pub fn inherited_remaining_ns(&self) -> Option<u64> {
        self.inherited
            .as_ref()
            .map(|deadline| deadline.remaining_ns().unwrap_or(0))
    }

    pub fn deadline(&self, wall_ns: Option<u64>) -> Option<ClockDeadline> {
        let local = wall_ns
            .map(|wall| ClockDeadline::from_started(self.clock.clone(), self.started_ns, wall));
        match (local, self.inherited.as_ref()) {
            (Some(local), Some(outer))
                if local.remaining_ns().unwrap_or(0) <= outer.remaining_ns().unwrap_or(0) =>
            {
                Some(local)
            }
            (_, Some(outer)) => Some(outer.clone()),
            (local, None) => local,
        }
    }

    pub fn child(&self, parent_wall_ns: Option<u64>) -> Self {
        match self.deadline(parent_wall_ns) {
            Some(deadline) => Self::under(deadline),
            None => Self::start(self.clock.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::budget::BudgetClock;
    use aiperf_core::clock::budget::BudgetPauseSource;
    use std::sync::{
        Arc,
        atomic::{AtomicI64, Ordering},
    };

    struct Pauses(AtomicI64);
    impl BudgetPauseSource for Pauses {
        fn excluded_ns(&self) -> i64 {
            self.0.load(Ordering::SeqCst)
        }
    }

    #[test]
    fn inherited_bound_is_not_restarted_and_child_grants_start_at_admission() {
        let clock = Rc::new(SimClock::new());
        let phase = ClockDeadline::from_started(clock.clone(), 0, 100);
        clock.advance_to(40);
        let session = SessionAllowance::under(phase);
        clock.advance_to(60);
        assert_eq!(session.elapsed_ns(), 20);
        assert_eq!(session.deadline(Some(80)).unwrap().remaining_ns(), Some(40));
        let child = session.child(Some(80));
        clock.advance_to(70);
        assert_eq!(child.deadline(Some(15)).unwrap().remaining_ns(), Some(5));
        assert_eq!(child.deadline(None).unwrap().remaining_ns(), Some(30));
    }

    #[test]
    fn working_only_session_keeps_its_pause_aware_clock() {
        let real = Rc::new(SimClock::new());
        let pauses = Arc::new(Pauses(AtomicI64::new(0)));
        let clock = BudgetClock::new(real.clone(), pauses.clone());
        let session = SessionAllowance::start(clock);
        real.advance_to(100);
        pauses.0.store(80, Ordering::SeqCst);
        assert_eq!(session.elapsed_ns(), 20);
        assert!(session.deadline(None).is_none());
    }
}
