// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scripted host-side engine support shared by the agentic hosted tests.

use std::collections::BTreeMap;

use crate::hosted::{
    ClientOutcome, EngineEvidence, EngineLedgerDigest, HostDisclosure, HostedWorkload,
    LedgerDigestBuilder, Observation, RequestId, SimInstant, StepInput, StepOutput, TerminalEcho,
    TerminalStatus, Usage,
};
use aiperf_core::protocol::protocol_dto::{PhaseCommonSpec, PhaseRoleSpec};

pub(super) fn instant(ns: i64) -> SimInstant {
    SimInstant::from_nanos(ns)
}

pub(super) fn disclosure() -> HostDisclosure {
    HostDisclosure {
        label: "scripted scheduled engine".into(),
        facts: BTreeMap::new(),
    }
}

pub(super) fn evidence() -> EngineEvidence {
    EngineEvidence {
        format: "test".into(),
        body: serde_json::json!({"opaque": true}),
    }
}

pub(super) fn common(name: &str, role: PhaseRoleSpec) -> PhaseCommonSpec {
    PhaseCommonSpec {
        name: name.into(),
        kind: Some(role),
        exclude_from_results: false,
        requests: None,
        sessions: None,
        sessions_from_dataset: false,
        duration: None,
        prefill_concurrency: None,
        grace_period: None,
        seamless: false,
        concurrency_ramp: None,
        prefill_ramp: None,
        rate_ramp: None,
        cancellation: None,
        adaptive_scale: None,
        agentic_cache_warmup_duration: None,
        warmup_requests_per_lane: None,
        agentic_warmup_grace_period: None,
        failed_request_threshold: None,
        rate_series: None,
    }
}

pub(super) fn ms(value: i64) -> i64 {
    value * 1_000_000
}

/// Read the five phase columns exported in a hosted native record.
pub(super) fn phase_columns(row: &serde_json::Value) -> [serde_json::Value; 5] {
    let metrics = &row["metrics"];
    assert!(metrics.is_object(), "every request has a native row: {row}");
    [
        "phase",
        "phase_index",
        "phase_name",
        "phase_kind",
        "profiling_index",
    ]
    .map(|column| metrics[column].clone())
}

/// Build the expected phase columns for one authored execution phase.
pub(super) fn authored_columns(
    phase: &str,
    phase_index: usize,
    name: &str,
    kind: &str,
    profiling_index: Option<usize>,
) -> [serde_json::Value; 5] {
    [
        serde_json::json!(phase),
        serde_json::json!(phase_index),
        serde_json::json!(name),
        serde_json::json!(kind),
        serde_json::json!(profiling_index),
    ]
}

/// Engine behaviour used by the moved agentic host-loop tests.
#[derive(Clone, Copy)]
pub(super) struct Script {
    latency_ns: i64,
    reply_tokens: fn(u64) -> Vec<u32>,
}

impl Script {
    pub(super) fn fixed(latency_ns: i64) -> Self {
        Self {
            latency_ns,
            reply_tokens: |_| vec![7],
        }
    }

    pub(super) fn distinct_replies(mut self) -> Self {
        self.reply_tokens = |sequence| {
            let first = 1_000 + sequence as u32 * 10;
            vec![first, first + 1]
        };
        self
    }
}

struct LiveRequest {
    arrival: i64,
    input_tokens: u32,
    due: i64,
    first_done: bool,
    is_prewarm: bool,
    sequence: u64,
}

pub(super) struct FakeEngine {
    script: Script,
    live: BTreeMap<RequestId, LiveRequest>,
    ledger: LedgerDigestBuilder,
    next_sequence: u64,
}

impl FakeEngine {
    pub(super) fn new(script: Script) -> Self {
        Self {
            script,
            live: BTreeMap::new(),
            ledger: LedgerDigestBuilder::new(),
            next_sequence: 0,
        }
    }

    pub(super) fn apply(&mut self, now: i64, output: StepOutput) -> Vec<Observation> {
        let mut facts = Vec::new();
        for id in output.cancels {
            if let Some(request) = self.live.remove(&id) {
                facts.push(self.terminal(id, now, &request, TerminalStatus::Canceled));
            }
        }
        for submit in output.submits {
            let sequence = self.next_sequence;
            self.next_sequence += 1;
            let request = LiveRequest {
                arrival: now,
                input_tokens: submit.prompt.ids.len() as u32,
                due: now + self.script.latency_ns,
                first_done: false,
                is_prewarm: submit.is_prewarm,
                sequence,
            };
            facts.push(Observation::Admitted {
                id: submit.id,
                at: instant(now),
                reused_tokens: 0,
            });
            assert!(self.live.insert(submit.id, request).is_none());
        }
        facts
    }

    pub(super) fn next_due(&self) -> Option<i64> {
        self.live.values().map(|request| request.due).min()
    }

    pub(super) fn complete_due(&mut self, now: i64) -> Vec<Observation> {
        let mut ready: Vec<_> = self
            .live
            .iter()
            .map(|(id, request)| (*id, request.sequence))
            .collect();
        ready.sort_unstable_by_key(|(_, sequence)| *sequence);
        let mut facts = Vec::new();
        // A token precedes the terminal for the same request.
        for (id, _) in &ready {
            let request = self.live.get_mut(id).expect("live request");
            if !request.is_prewarm && !request.first_done && request.due <= now {
                request.first_done = true;
                for token_id in (self.script.reply_tokens)(request.sequence) {
                    facts.push(Observation::Token {
                        id: *id,
                        at: instant(request.due),
                        token_id,
                    });
                }
            }
        }
        for (id, _) in ready {
            if self.live[&id].due > now {
                continue;
            }
            let request = self.live.remove(&id).expect("live request");
            facts.push(self.terminal(id, request.due, &request, TerminalStatus::Completed));
        }
        facts
    }

    fn terminal(
        &mut self,
        id: RequestId,
        at: i64,
        request: &LiveRequest,
        status: TerminalStatus,
    ) -> Observation {
        let output_tokens = if request.first_done {
            (self.script.reply_tokens)(request.sequence).len() as u32
        } else {
            0
        };
        self.ledger
            .record(id, status, instant(at), output_tokens)
            .expect("unique terminal");
        Observation::Terminal {
            id,
            at: instant(at),
            status,
            echo: TerminalEcho {
                arrival: instant(request.arrival),
                input_tokens: request.input_tokens,
            },
            usage: Usage::default(),
            cause: None,
        }
    }

    pub(super) fn into_digest(self) -> (EngineLedgerDigest, ()) {
        (self.ledger.finish(), ())
    }
}

/// Explicit disabled-delay host: close start and send feedback rounds before
/// transferring engine custody. This acts on submissions, never infers lifecycle
/// facts from later tokens or terminals, and retains all newly returned actions.
pub(super) fn zero_delay_host(mut output: StepOutput, work: &mut HostedWorkload) -> StepOutput {
    let Some(at) = output.submits.first().map(|request| request.ready_at) else {
        return output;
    };
    let mut queued = std::mem::take(&mut output.submits);
    let mut awaiting_engine: Vec<crate::hosted::SubmitRequest> = Vec::new();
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
