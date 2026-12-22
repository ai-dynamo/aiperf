// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The issuer's agentic replay loop: route the nodes the controller's agentic
//! driver issues, one credit per node, and announce each phase boundary once
//! the driver's phase has settled every node it routed.
//!
//! Pacing, admission, concurrency and phase termination belong to the driver;
//! this loop owns placement, the credit lane, liveness, eviction and the
//! ordered `PhaseComplete` broadcast that ends each worker group's phase.

use super::super::super::agentic_routing::{
    AgenticIssuerCommand, AgenticIssuerLink, AgenticRelayCursor,
};
use super::super::router::{CreditRouterError, IssueCredit};
use super::super::transport::CreditTransportError;
use aiperf_workloads::routing::ids::CreditId;

use super::{
    ControllerCreditIssuer, CreditCommandSink, CreditEventSource, CreditIssuerError, IssuerOutcome,
};

impl<S: CreditCommandSink> ControllerCreditIssuer<S, AgenticRelayCursor> {
    /// Route every node the controller's agentic driver issues until the
    /// driver ends, broadcasting each of the `phase_count` lowered phases'
    /// boundaries in order.
    ///
    /// Fails closed when the driver and the lowered phase list disagree: a
    /// node outside a started phase, phases out of order, an overlapping
    /// (seamless) phase handoff, or a driver that ends before every phase
    /// completed. A node must never execute under another phase's identity.
    pub(crate) async fn run_agentic<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        phases: &[super::IssuerPhase],
        link: &mut AgenticIssuerLink,
    ) -> Result<IssuerOutcome, CreditIssuerError> {
        let phase_count = u32::try_from(phases.len())
            .map_err(|_| driver_fault("agentic phase count exceeds u32".to_owned()))?;
        let mut completed: u32 = 0;
        let mut active: Option<u32> = None;
        let mut phase_credit_index: u64 = 0;
        // Request uuid -> credit for this phase's routed nodes, so a node
        // cancellation is a lookup rather than a scan of everything in flight.
        let mut credits_by_node: std::collections::HashMap<uuid::Uuid, CreditId> =
            std::collections::HashMap::new();
        loop {
            // A ready driver command wins the select below; it must not bypass
            // the same periodic liveness cadence as an idle command stream.
            if let Some(policy) = self.liveness {
                self.sweep_if_due(source, policy)?;
            }
            // The driver's START sidecar can wait before PhaseStarted reaches
            // this link. Enroll by the next typed phase, not that late signal.
            if let Some(phase) = phases.get(completed as usize) {
                self.enroll_warmup_metrics_cohort(source, completed, phase)?;
            }
            self.replay_missed_phase_boundaries(source).await?;
            let command = tokio::select! {
                biased;
                command = link.commands.recv() => command,
                result = self.service_one_event(source, 0) => {
                    result?;
                    continue;
                }
            };
            match command {
                Some(AgenticIssuerCommand::PhaseStarted(phase)) => {
                    if active.is_some() || phase != completed || phase >= phase_count {
                        return Err(driver_fault(format!(
                            "agentic phase {phase} started while phase {active:?} is active \
                             and {completed} of {phase_count} phase(s) completed; agentic \
                             phases must run one at a time, in lowered order"
                        )));
                    }
                    self.dispatcher
                        .router_mut()
                        .set_execution_phase(phase, phases[phase as usize].profiling);
                    active = Some(phase);
                    phase_credit_index = 0;
                }
                Some(AgenticIssuerCommand::Issue(node)) => {
                    if active != Some(node.phase_index) {
                        return Err(driver_fault(format!(
                            "agentic node for template {} names lowered phase {} while phase \
                             {active:?} is active",
                            node.template_id, node.phase_index
                        )));
                    }
                    let uuid = node.request_uuid;
                    let credit = self
                        .issue_agentic_node(source, node, phase_credit_index)
                        .await?;
                    credits_by_node.insert(uuid, credit);
                    phase_credit_index += 1;
                }
                Some(AgenticIssuerCommand::PhaseEnded(phase)) => {
                    if active != Some(phase) {
                        return Err(driver_fault(format!(
                            "agentic phase {phase} ended while phase {active:?} is active"
                        )));
                    }
                    // The driver's phase completes only after every node it
                    // routed settled; anything still held here is a node
                    // whose terminal has not crossed the lane yet.
                    while !self.in_flight.is_empty() {
                        self.service_one_event(source, 0).await?;
                    }
                    self.complete_phase(source, phase).await?;
                    match self
                        .await_warmup_metrics_barrier(source, &phases[phase as usize])
                        .await
                    {
                        Ok(()) => {}
                        Err(CreditIssuerError::Cancelled) => {
                            return Err(CreditIssuerError::Cancelled);
                        }
                        Err(error) => return Err(error),
                    }
                    link.phase_acknowledged.send_replace(Some(phase));
                    credits_by_node.clear();
                    active = None;
                    completed += 1;
                }
                Some(AgenticIssuerCommand::CancelNode(uuid)) => {
                    // A node that already settled has nothing left to cancel.
                    if let Some(credit) = credits_by_node
                        .remove(&uuid)
                        .filter(|credit| self.in_flight.contains_key(credit))
                    {
                        let cancel = self.dispatcher.cancel_credit(credit);
                        self.submit_servicing(source, cancel, 0).await?;
                    }
                }
                Some(AgenticIssuerCommand::CancelAll) => {
                    let sweep = self.dispatcher.cancel_all();
                    self.submit_servicing(source, sweep, 0).await?;
                }
                Some(AgenticIssuerCommand::Fault(detail)) => return Err(driver_fault(detail)),
                Some(AgenticIssuerCommand::Finished) | None => break,
            }
        }
        if completed != phase_count || active.is_some() {
            return Err(driver_fault(format!(
                "the controller's agentic driver ended after {completed} of {phase_count} \
                 phase(s); worker groups cannot be released mid-phase"
            )));
        }
        self.finalize_ordinary_controls(source).await?;
        Ok(self.outcome.clone())
    }

    /// Place and send one node, retrying while every group is momentarily
    /// unroutable but some group can still carry work.
    async fn issue_agentic_node<E: CreditEventSource>(
        &mut self,
        source: &mut E,
        node: Box<aiperf_workloads::scheduling::credit_work::agentic::AgenticTurnIdentity>,
        phase_credit_index: u64,
    ) -> Result<CreditId, CreditIssuerError> {
        let planned = AgenticRelayCursor::plan(node);
        loop {
            if let Some(policy) = self.liveness {
                self.sweep_if_due(source, policy)?;
            }
            let request = IssueCredit {
                cache_bust: None,
                x_correlation_id: planned.x_correlation_id.clone(),
                parent_correlation_id: None,
                conversation_index: planned.conversation_index,
                turn_index: planned.turn_index,
                is_final_turn: planned.is_final_turn,
                has_forks: false,
                dispatch_ordinal: self.next_dispatch_ordinal,
                phase_credit_index,
                no_request: false,
                agentic: planned.agentic.clone(),
                graph_loop: None,
            };
            self.replay_missed_phase_boundaries(source).await?;
            match self.dispatcher.issue_cursor(&request) {
                Ok((Some(placement), send)) => {
                    *self
                        .outcome
                        .placements
                        .entry(placement.worker_group_id)
                        .or_insert(0) += 1;
                    self.in_flight.insert(placement.credit, planned);
                    self.outcome.issued += 1;
                    self.next_dispatch_ordinal += 1;
                    self.submit_servicing(source, send, 0).await?;
                    return Ok(placement.credit);
                }
                Ok((None, _)) => {
                    // Only a `no_request` credit defers, and an agentic node is
                    // never one: this is an issuer invariant fault, not I/O.
                    return Err(driver_fault(
                        "credit dispatcher deferred an agentic node it never marked no_request"
                            .to_owned(),
                    ));
                }
                Err(CreditTransportError::Router(CreditRouterError::NoDispatchableWorkerGroup)) => {
                    if !self.has_routable_worker_group() {
                        return Err(CreditIssuerError::NoWorkerGroups { remaining: 1 });
                    }
                    self.service_one_event(source, 1).await?;
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
}

fn driver_fault(detail: String) -> CreditIssuerError {
    CreditIssuerError::AgenticDriver(detail)
}
