// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph lifecycle gates over the existing authenticated, bounded credit lane.
//! Warmup executes its own local graph loop: readiness, start, and finalized
//! completion are directives, never fabricated credits or request returns.

use std::cell::Cell;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use {crate::timing::LocalPhaseFuture, crate::timing::PhaseExecutionError};

use crate::graph::credit_work::ControllerGraphLane;
use {
    crate::scheduling::credit_work::ControllerWorkCommand,
    crate::scheduling::credit_work::WorkerCreditEvent,
};

const HEARTBEAT_NS: i64 = 5_000_000_000;

/// One graph phase's setup gate and, for autonomous warmup, control pump.
/// The runner awaits setup before anchoring its Clock-driven lifecycle budget.
pub struct GraphPhaseControl {
    control: ControllerGraphLane,
    phase: u32,
    clock: Rc<dyn Clock>,
    warmup_directive: bool,
    started: Cell<bool>,
    next_heartbeat_ns: Cell<i64>,
}

impl GraphPhaseControl {
    pub fn new(
        control: ControllerGraphLane,
        phase: u32,
        clock: Rc<dyn Clock>,
        warmup_directive: bool,
    ) -> Self {
        Self {
            control,
            phase,
            next_heartbeat_ns: Cell::new(clock.now_ns().saturating_add(HEARTBEAT_NS)),
            clock,
            warmup_directive,
            started: Cell::new(false),
        }
    }

    fn error(&self, detail: impl std::fmt::Display) -> PhaseExecutionError {
        PhaseExecutionError::new(format!("graph phase {} control: {detail}", self.phase))
    }

    async fn recv(&self) -> Result<ControllerWorkCommand, PhaseExecutionError> {
        loop {
            let remaining = self
                .next_heartbeat_ns
                .get()
                .saturating_sub(self.clock.now_ns())
                .max(0);
            let sleep = self.clock.clone().sleep(remaining);
            tokio::select! {
                command = self.control.recv() => {
                    return command.map_err(|error| self.error(error))?
                        .ok_or_else(|| self.error("lane closed before its phase boundary"));
                }
                result = self.control.service_report() => {
                    result.map_err(|error| self.error(error))?;
                }
                () = self.control.ledger.changed.notified() => {}
                () = sleep => {
                    self.control.queue_report(WorkerCreditEvent::GraphPhaseReady { phase: self.phase });
                    self.next_heartbeat_ns.set(self.clock.now_ns().saturating_add(HEARTBEAT_NS));
                }
            }
        }
    }

    fn service(&self, command: ControllerWorkCommand) -> Result<(), PhaseExecutionError> {
        match command {
            ControllerWorkCommand::Ping { at } => {
                self.control
                    .queue_report(WorkerCreditEvent::Pong { ping_at: at });
                Ok(())
            }
            ControllerWorkCommand::GraphPrefillTarget {
                phase,
                generation,
                limit,
            } if phase == self.phase && !self.warmup_directive => self
                .control
                .apply_node_target(phase, generation, limit)
                .map_err(|error| self.error(error)),
            ControllerWorkCommand::Shutdown => Err(self.error("controller shut down the phase")),
            // A round-trip probe echo is addressed only to a group that pinged,
            // and a graph directive never pings: the cross-host clock-offset
            // tracker is a scheduled-credit-workload concern. Tolerated rather
            // than faulted so a benign stray echo cannot fail the phase, which
            // is how the other two consumers of this vocabulary handle it.
            ControllerWorkCommand::TimePong { .. } => Ok(()),
            _ => Err(self.error("unexpected command for this phase's directive state")),
        }
    }

    /// Announce readiness and await start, servicing node targets before the
    /// lifecycle clock starts. A target ACK follows the actual placement update.
    pub async fn start(&self) -> Result<(), PhaseExecutionError> {
        // Trace-credit members must be routable before their setup Ready, not
        // race to rejoin after BeginGraphPhase. The issuer sends that start to
        // every member before issuing credits on the same ordered lane.
        self.control
            .announce_phase(self.phase, !self.warmup_directive);
        loop {
            match self.recv().await? {
                ControllerWorkCommand::BeginGraphPhase { phase } if phase == self.phase => {
                    self.started.set(true);
                    return Ok(());
                }
                command => self.service(command)?,
            }
        }
    }

    /// Pump control and liveness while the existing autonomous warmup executes.
    pub async fn execute_warmup(
        &self,
        work: LocalPhaseFuture<Result<(), PhaseExecutionError>>,
    ) -> Result<(), PhaseExecutionError> {
        if !self.warmup_directive || !self.started.get() {
            return Err(self.error("warmup directive has not started"));
        }
        tokio::pin!(work);
        loop {
            tokio::select! {
                result = &mut work => return result,
                command = self.recv() => self.service(command?)?,
            }
        }
    }

    /// Acknowledge only after drain and handoff finalization. The controller's
    /// boundary then releases this worker group into the next phase.
    pub async fn finish_warmup(&self, successful: bool) -> Result<(), PhaseExecutionError> {
        self.control
            .queue_report(WorkerCreditEvent::GraphWarmupCompleted {
                phase: self.phase,
                successful: successful && self.started.get(),
            });
        loop {
            match self.recv().await? {
                ControllerWorkCommand::PhaseComplete { phase } if phase == self.phase => {
                    self.control
                        .drain_reports()
                        .await
                        .map_err(|error| self.error(error))?;
                    return Ok(());
                }
                command => self.service(command)?,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduling::credit_work::CreditWorkSource;
    use async_trait::async_trait;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    struct DirectiveLane {
        commands: RefCell<VecDeque<ControllerWorkCommand>>,
        reports: RefCell<Vec<WorkerCreditEvent>>,
        begun: Cell<Option<u32>>,
    }
    #[async_trait(?Send)]
    impl CreditWorkSource for DirectiveLane {
        async fn recv(&self) -> anyhow::Result<Option<ControllerWorkCommand>> {
            let command = self.commands.borrow_mut().pop_front();
            match command {
                Some(command) => Ok(Some(command)),
                None => std::future::pending().await,
            }
        }
        async fn report(&self, event: WorkerCreditEvent) -> anyhow::Result<()> {
            match &event {
                WorkerCreditEvent::GraphPhaseReady { phase }
                    if self.begun.replace(Some(*phase)) != Some(*phase) =>
                {
                    self.commands
                        .borrow_mut()
                        .push_back(ControllerWorkCommand::BeginGraphPhase { phase: *phase });
                }
                WorkerCreditEvent::GraphWarmupCompleted { phase, .. } => {
                    self.commands
                        .borrow_mut()
                        .push_back(ControllerWorkCommand::PhaseComplete { phase: *phase });
                }
                _ => {}
            }
            self.reports.borrow_mut().push(event);
            Ok(())
        }
        fn worker_slots(&self) -> u32 {
            2
        }
    }

    #[test]
    fn graph_phase_setup_declares_trace_dispatchability_before_readiness() {
        for warmup_directive in [false, true] {
            let lane = Rc::new(DirectiveLane {
                commands: RefCell::new(VecDeque::new()),
                reports: RefCell::new(Vec::new()),
                begun: Cell::new(None),
            });
            let graph_lane = ControllerGraphLane::new(lane.clone());
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(
                aiperf_core::clock::RealClockAnchor::now(),
            );
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    for phase in 0..2 {
                        if phase != 0 {
                            // The previous trace source leaves dispatchability
                            // before the next phase announces its setup Ready.
                            graph_lane.queue_report(WorkerCreditEvent::Dispatchable(false));
                        }
                        let control =
                            graph_lane.phase_control(phase, clock.clone(), warmup_directive);
                        control.start().await.unwrap();
                        assert!(control.started.get());
                        let reports = lane.reports.borrow();
                        assert!(matches!(reports.as_slice(), [..,
                            WorkerCreditEvent::Dispatchable(dispatchable),
                            WorkerCreditEvent::GraphPhaseReady { phase: ready_phase },
                        ] if *dispatchable != warmup_directive && *ready_phase == phase));
                        assert_eq!(reports.len(), (phase as usize + 1) * 3);
                    }
                });
            assert_eq!(
                lane.reports
                    .borrow()
                    .iter()
                    .filter(|event| matches!(
                        event,
                        WorkerCreditEvent::Connected { worker_slots: 2 }
                    ))
                    .count(),
                1,
            );
        }
    }

    #[test]
    fn graph_warmup_start_and_finalized_completion_never_mint_or_return_credits() {
        for successful in [true, false] {
            let lane = Rc::new(DirectiveLane {
                commands: RefCell::new(VecDeque::new()),
                reports: RefCell::new(Vec::new()),
                begun: Cell::new(None),
            });
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::from_anchor(
                aiperf_core::clock::RealClockAnchor::now(),
            );
            let control = ControllerGraphLane::new(lane.clone()).phase_control(0, clock, true);
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap()
                .block_on(async {
                    control.start().await.unwrap();
                    control
                        .execute_warmup(Box::pin(async { Ok(()) }))
                        .await
                        .unwrap();
                    control.finish_warmup(successful).await.unwrap();
                });
            let reports = lane.reports.borrow();
            assert!(reports.iter().any(|event| matches!(event, WorkerCreditEvent::GraphWarmupCompleted { phase: 0, successful: value } if *value == successful)));
            assert!(!reports.iter().any(|event| matches!(
                event,
                WorkerCreditEvent::Return { .. }
                    | WorkerCreditEvent::FirstToken { .. }
                    | WorkerCreditEvent::Heartbeat(_)
            )));
        }
    }
}
