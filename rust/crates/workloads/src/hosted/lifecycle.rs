// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Request-local client boundaries, independent of engine scheduler admission.

use crate::hosted::{ContractViolation, Observation, RequestId, SimInstant};

/// Absolute host-clock facts. Source callbacks are converted from their native
/// run-relative domain once, at registration. An authored schedule retains its
/// native raw coordinate instead of being silently shifted by the run origin.
pub(crate) struct ClientLifecycle {
    pub ready_at: SimInstant,
    pub source_issued_at: SimInstant,
    pub has_credit_timestamp: bool,
    pub worker_drop_at: Option<SimInstant>,
    pub authored_schedule_ns: Option<i64>,
    pub authored_schedule_at_ns: Option<i64>,
    pub transport_started_at: Option<SimInstant>,
    pub request_sent_at: Option<SimInstant>,
    pub engine_arrived_at: Option<SimInstant>,
    pub start_feedback_delivered: bool,
    pub withdrawn_at: Option<SimInstant>,
    pub engine_admissions: Vec<(SimInstant, u32)>,
}

impl ClientLifecycle {
    pub fn new(
        id: RequestId,
        ready_at: SimInstant,
        origin: i64,
        source_issued_ns: i64,
        has_credit_timestamp: bool,
        worker_drop_ns: Option<i64>,
        authored_schedule_ns: Option<i64>,
    ) -> Result<Self, ContractViolation> {
        let absolute = |relative: i64| {
            if relative < 0 {
                return Err(invalid(id, "source timestamp before run origin"));
            }
            origin
                .checked_add(relative)
                .map(SimInstant::from_nanos)
                .ok_or_else(|| invalid(id, "source timestamp overflow"))
        };
        let source_issued_at = absolute(source_issued_ns)?;
        let worker_drop_at = worker_drop_ns.map(absolute).transpose()?;
        if source_issued_at > ready_at {
            return Err(invalid(id, "source issuance after handoff"));
        }
        if worker_drop_at.is_some_and(|at| at < source_issued_at || at > ready_at) {
            return Err(invalid(
                id,
                "worker drop outside source issuance and handoff",
            ));
        }
        Ok(Self {
            ready_at,
            source_issued_at,
            has_credit_timestamp,
            worker_drop_at,
            authored_schedule_ns,
            authored_schedule_at_ns: None,
            transport_started_at: None,
            request_sent_at: None,
            engine_arrived_at: None,
            start_feedback_delivered: false,
            withdrawn_at: None,
            engine_admissions: Vec::new(),
        })
    }

    /// Validate before any observer callback, dependent workload release or
    /// settlement. Send and engine arrival are independent after start: an
    /// early response can arrive before the body has finished sending.
    pub fn observe(
        &mut self,
        id: RequestId,
        at: SimInstant,
        now: SimInstant,
        observation: &Observation,
    ) -> Result<(), ContractViolation> {
        if at < self.ready_at {
            return Err(invalid(id, "observation before handoff readiness"));
        }
        match observation {
            Observation::TransportStarted { .. } => {
                if at != now {
                    return Err(invalid(
                        id,
                        "transport start must be delivered at its current instant",
                    ));
                }
                if self.transport_started_at.is_some() {
                    return Err(invalid(id, "duplicate transport start"));
                }
                self.check_schedule_span(id, at)?;
                self.transport_started_at = Some(at);
            }
            Observation::RequestSent { .. } => {
                if at != now {
                    return Err(invalid(
                        id,
                        "send completion must be delivered at its current instant",
                    ));
                }
                self.require_start(id, at)?;
                if self.request_sent_at.is_some() {
                    return Err(invalid(id, "duplicate send completion"));
                }
                self.request_sent_at = Some(at);
            }
            Observation::EngineArrived { .. } => {
                self.require_start(id, at)?;
                if self.engine_arrived_at.is_some() {
                    return Err(invalid(id, "duplicate engine arrival"));
                }
                self.engine_arrived_at = Some(at);
            }
            Observation::WithdrawnBeforeDispatch { .. } => {
                if self.transport_started_at.is_some() {
                    return Err(invalid(id, "pre-dispatch withdrawal after transport start"));
                }
                self.withdrawn_at = Some(at);
            }
            Observation::TerminalBeforeEngine { .. } => {
                self.require_start(id, at)?;
                if self.engine_arrived_at.is_some() {
                    return Err(invalid(id, "client-only settlement after engine arrival"));
                }
                self.check_schedule_span(id, at)?;
            }
            Observation::Admitted { reused_tokens, .. } => {
                self.require_engine(id, at)?;
                if self
                    .engine_admissions
                    .last()
                    .is_some_and(|(previous, _)| at < *previous)
                {
                    return Err(invalid(id, "engine admission before previous admission"));
                }
                self.engine_admissions.push((at, *reused_tokens));
            }
            Observation::Token { .. } | Observation::Terminal { .. } => {
                self.require_engine(id, at)?;
                self.check_schedule_span(id, at)?;
            }
            Observation::EngineMetrics { .. } => {}
        }
        Ok(())
    }

    fn require_start(&self, id: RequestId, at: SimInstant) -> Result<(), ContractViolation> {
        match self.transport_started_at {
            None => Err(invalid(id, "transport start is required")),
            Some(start) if at < start => Err(invalid(id, "observation before transport start")),
            Some(_) => Ok(()),
        }
    }

    fn require_engine(&self, id: RequestId, at: SimInstant) -> Result<(), ContractViolation> {
        match self.engine_arrived_at {
            None => Err(invalid(id, "engine arrival is required")),
            Some(arrival) if at < arrival => {
                Err(invalid(id, "engine observation before engine arrival"))
            }
            Some(_) => Ok(()),
        }
    }

    fn check_schedule_span(&self, id: RequestId, at: SimInstant) -> Result<(), ContractViolation> {
        if self
            .authored_schedule_at_ns
            .is_some_and(|scheduled| at.as_nanos().checked_sub(scheduled).is_none())
        {
            return Err(invalid(id, "authored schedule interval overflow"));
        }
        Ok(())
    }

    pub fn diagnostics(
        &self,
        first_content: Option<SimInstant>,
        last_content: Option<SimInstant>,
        terminal: Option<SimInstant>,
    ) -> serde_json::Value {
        let nanos = |at: Option<SimInstant>| at.map(SimInstant::as_nanos);
        let difference = |end: Option<SimInstant>, start: Option<SimInstant>| {
            end.zip(start)
                .and_then(|(end, start)| end.as_nanos().checked_sub(start.as_nanos()))
        };
        let schedule_difference = |end: Option<SimInstant>| {
            nanos(end)
                .zip(self.authored_schedule_at_ns)
                .and_then(|(end, start)| end.checked_sub(start))
        };
        serde_json::json!({
            "diagnostic": true,
            "clock_domain": "absolute host nanoseconds; native metrics are run-relative; authored schedule uses raw native coordinates",
            "ready_at_ns": self.ready_at.as_nanos(),
            "source_issued_at_ns": self.source_issued_at.as_nanos(),
            "credit_issued_at_ns": self.has_credit_timestamp.then_some(self.source_issued_at.as_nanos()),
            "worker_drop_at_ns": nanos(self.worker_drop_at),
            "authored_schedule_ns": self.authored_schedule_ns,
            "authored_schedule_at_ns": self.authored_schedule_at_ns,
            "transport_started_at_ns": nanos(self.transport_started_at),
            "request_sent_at_ns": nanos(self.request_sent_at),
            "engine_arrived_at_ns": nanos(self.engine_arrived_at),
            "first_content_at_ns": nanos(first_content),
            "last_content_at_ns": nanos(last_content),
            "settled_at_ns": nanos(terminal.or(self.withdrawn_at)),
            "ready_to_transport_ns": difference(self.transport_started_at, Some(self.ready_at)),
            "transport_to_sent_ns": difference(self.request_sent_at, self.transport_started_at),
            "sent_to_engine_ns": difference(self.engine_arrived_at, self.request_sent_at),
            "schedule_to_transport_ns": schedule_difference(self.transport_started_at),
            "schedule_to_content_ns": schedule_difference(last_content),
            "ready_to_content_ns": difference(last_content, Some(self.ready_at)),
            "ready_to_terminal_ns": difference(terminal, Some(self.ready_at)),
            "transport_to_terminal_ns": difference(terminal, self.transport_started_at),
            "schedule_to_terminal_ns": schedule_difference(terminal),
            "engine_admissions": self.engine_admissions.iter().map(|(at, reused)| {
                serde_json::json!({ "at_ns": at.as_nanos(), "reused_tokens": reused })
            }).collect::<Vec<_>>(),
        })
    }
}

fn invalid(id: RequestId, rule: &'static str) -> ContractViolation {
    ContractViolation::Lifecycle { id, rule }
}
