// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic stand-in engine driving the native per-request report path.

// The seam's private binding, opened to these tests by the workloads
// `test-util` feature; embedding consumers never see it.
use aiperf_workloads::hosted::binding;
use aiperf_workloads::hosted::{
    ClientOutcome, HostedWorkload, Observation, RejectionCause, SimInstant, StepInput, StepOutput,
    TerminalStatus,
};

#[path = "integration/frozen_reports.rs"]
mod frozen_reports;
#[path = "integration/graph_formats.rs"]
mod graph_formats;
#[path = "integration/negative_gates.rs"]
mod negative_gates;
#[path = "integration/participant_isolation.rs"]
mod participant_isolation;
#[path = "integration/phase_window_metrics.rs"]
mod phase_window_metrics;
#[path = "integration/public_contract.rs"]
mod public_contract;
#[path = "integration/replay_parity.rs"]
mod replay_parity;
#[path = "integration/rng_backend.rs"]
mod rng_backend;

/// Explicit disabled-delay host: close start and send feedback rounds before
/// transferring engine custody. This acts on submissions, never infers lifecycle
/// facts from later tokens or terminals, and retains all newly returned actions.
pub(super) fn zero_delay_host(mut output: StepOutput, work: &mut HostedWorkload) -> StepOutput {
    let Some(at) = output.submits.first().map(|request| request.ready_at) else {
        return output;
    };
    let mut queued = std::mem::take(&mut output.submits);
    let mut awaiting_engine: Vec<aiperf_workloads::hosted::SubmitRequest> = Vec::new();
    while !queued.is_empty() {
        let mut active = std::mem::take(&mut queued);
        for stage in 0..2 {
            if active.is_empty() {
                break;
            }
            let observations: Vec<_> = active
                .iter()
                .map(|request| {
                    assert_eq!(request.ready_at, at, "handoff must be stamped at emission");
                    if stage == 0 {
                        Observation::TransportStarted { id: request.id, at }
                    } else {
                        Observation::RequestSent { id: request.id, at }
                    }
                })
                .collect();
            let mut reaction = work
                .step(StepInput {
                    now: at,
                    observations: &observations,
                    halt: None,
                })
                .expect("explicit zero-delay lifecycle round");
            loop {
                queued.append(&mut reaction.submits);
                let mut acknowledgements = Vec::new();
                for id in reaction.cancels {
                    if let Some(index) = queued.iter().position(|request| request.id == id) {
                        queued.remove(index);
                        acknowledgements.push(Observation::WithdrawnBeforeDispatch { id, at });
                    } else {
                        let started = if let Some(index) =
                            active.iter().position(|request| request.id == id)
                        {
                            active.remove(index);
                            true
                        } else if let Some(index) =
                            awaiting_engine.iter().position(|request| request.id == id)
                        {
                            awaiting_engine.remove(index);
                            true
                        } else {
                            false
                        };
                        if started {
                            acknowledgements.push(Observation::TerminalBeforeEngine {
                                id,
                                at,
                                outcome: ClientOutcome::Canceled,
                            });
                        } else {
                            output.cancels.push(id);
                        }
                    }
                }
                output.scrape |= reaction.scrape;
                output.next_wakeup = reaction.next_wakeup;
                if acknowledgements.is_empty() {
                    break;
                }
                reaction = work
                    .step(StepInput {
                        now: at,
                        observations: &acknowledgements,
                        halt: None,
                    })
                    .expect("explicit zero-delay cancellation acknowledgement");
            }
        }
        awaiting_engine.append(&mut active);
    }
    // Close every newly enabled start/send reaction before claiming engine
    // custody. The engine script receives only these surviving submissions.
    if !awaiting_engine.is_empty() {
        let observations: Vec<_> = awaiting_engine
            .iter()
            .map(|request| Observation::EngineArrived { id: request.id, at })
            .collect();
        let mut reaction = work
            .step(StepInput {
                now: at,
                observations: &observations,
                halt: None,
            })
            .expect("explicit zero-delay engine arrival round");
        assert!(
            reaction.submits.is_empty(),
            "engine arrival has no workload callback"
        );
        assert!(
            reaction
                .cancels
                .iter()
                .all(|id| !awaiting_engine.iter().any(|request| request.id == *id)),
            "engine arrival has no workload callback"
        );
        output.cancels.append(&mut reaction.cancels);
        output.scrape |= reaction.scrape;
        output.next_wakeup = reaction.next_wakeup;
    }
    output.submits = awaiting_engine;
    output
}
