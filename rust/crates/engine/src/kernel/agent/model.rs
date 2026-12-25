// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session-local settled model-call seam. No request plane or body builder.

use crate::kernel::agent::history::ChatHistory;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::credit::TurnIssueRefusal;
use aiperf_core::model::exchange::measure::CaptureOverflowKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::wire::ChatMessage;
use aiperf_core::model::exchange::wire::ChatRole;
use aiperf_core::model::exchange::wire::ToolCallFunction;
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_core::model::exchange::wire::ToolCallKind;
use aiperf_core::model::exchange::wire::ToolCallWire;
use aiperf_workloads::agent::action::ModelCall;
use async_trait::async_trait;
use std::cell::RefCell;
use std::collections::VecDeque;
use uuid::Uuid;

/// Terminal model-call result. The caller must never drop a live call future.
#[derive(Debug, Clone)]
pub enum ModelCallOutcome {
    /// A settled ordinary request with its standard record linkage.
    Completed {
        /// Complete assistant message.
        message: ChatMessage,
        /// Typed provider finish.
        finish: FinishReason,
        /// Server-reported usage.
        usage: Usage,
        /// Standard request record UUID.
        record_uuid: Uuid,
        /// Request start timestamp.
        start_ns: i64,
        /// First meaningful token timestamp, when observed.
        first_token_ns: Option<i64>,
        /// Settled request timestamp.
        end_ns: i64,
    },
    /// Typed provider failure.
    Failed {
        /// Failure class.
        class: ProviderFailureClass,
    },
    /// Context overflow, either provider-reported or projected before issue.
    ContextOverflow,
    /// Model-attributable output format rejection.
    ModelOutputRejected {
        /// Rejection kind.
        kind: FormatErrorKind,
        /// The issued request's standard record UUID — the join key to the
        /// request plane's raw capture. The rejection carries no assembled
        /// output (the endpoint refused the stream before a finish frame),
        /// but the request was issued, so its record linkage exists.
        record_uuid: Uuid,
    },
    /// Cancellation observed before issue, during backoff, or after settlement.
    Cancelled {
        /// Abort source.
        source: CancelSource,
    },
    /// A capture budget tripped.
    Overflow {
        /// The budget unit.
        kind: CaptureOverflowKind,
    },
    /// Request was refused before issue; runner distinguishes turn zero.
    Refused {
        /// Request-plane refusal.
        reason: TurnIssueRefusal,
    },
    /// Grace escalation aborted dispatch.
    Aborted,
    /// Request-plane settlement integrity was lost, including a missing sender
    /// without an abort or an unconfirmed reservation rollback.
    SettlementLost,
}

/// The runtime adapter owns the session abort token and returns after settlement.
#[async_trait(?Send)]
pub trait ModelClient {
    /// Retain the native session allowance and its owning clock.
    /// Transport deadlines and retry pacing remain on the real measurement clock.
    /// Clients without internal waits need no additional deadline state.
    fn set_deadline(&self, _deadline: Option<ClockDeadline>) {}

    /// Bind the allowance domain for paired backend-admission observations.
    fn set_allowance_clock(&self, _clock: std::rc::Rc<dyn aiperf_core::clock::Clock>) {}

    /// Last settled call's actual backend admission, on the bound allowance clock.
    /// Missing observations never justify refunding an unmeasured logical queue wait.
    fn allowance_admitted_ns(&self) -> Option<i64> {
        None
    }

    /// Bind finite physical tries and seeded jitter from the resolved session policy.
    fn set_retry_policy(&self, _policy: aiperf_core::model::agent::spec::ModelRetryPolicy) {}

    /// Issue exactly this call, using the append-only history projection.
    async fn call(&self, call: &ModelCall, history: &ChatHistory) -> ModelCallOutcome;
}

/// Deterministic FIFO model fake; exhaustion is a typed harness fault.
#[derive(Debug)]
pub struct ScriptedModelClient {
    outcomes: RefCell<VecDeque<ModelCallOutcome>>,
}
impl ScriptedModelClient {
    /// Construct from prebuilt settled results.
    pub fn new(outcomes: impl IntoIterator<Item = ModelCallOutcome>) -> Self {
        Self {
            outcomes: RefCell::new(outcomes.into_iter().collect()),
        }
    }
    /// Echo once per call, with stable IDs/UUIDs and zero-duration model work.
    pub fn echo_turns(turns: u32) -> Self {
        let mut outcomes = Vec::with_capacity(turns as usize);
        for turn in 0..turns {
            // "echo-" plus a base-10 u32 is at most 15 bytes, always inside
            // ToolCallId's 1..=256 bound: this construction cannot fail. If
            // the invariant were ever broken, ending the fixture early
            // surfaces as a typed SettlementLost rather than a worker panic.
            let Ok(id) = ToolCallId::new(format!("echo-{turn}")) else {
                break;
            };
            outcomes.push(ModelCallOutcome::Completed {
                message: ChatMessage {
                    role: ChatRole::Assistant,
                    content: None,
                    tool_calls: vec![ToolCallWire {
                        id,
                        kind: ToolCallKind::Function,
                        function: ToolCallFunction {
                            name: "echo".into(),
                            arguments: "{}".into(),
                        },
                    }],
                    tool_call_id: None,
                    reasoning: None,
                },
                finish: FinishReason::ToolCalls,
                usage: Usage::default(),
                record_uuid: Uuid::from_u64_pair(0, u64::from(turn) + 1),
                start_ns: 0,
                first_token_ns: None,
                end_ns: 0,
            });
        }
        Self::new(outcomes)
    }
}
#[async_trait(?Send)]
impl ModelClient for ScriptedModelClient {
    async fn call(&self, _: &ModelCall, _: &ChatHistory) -> ModelCallOutcome {
        self.outcomes
            .borrow_mut()
            .pop_front()
            .unwrap_or(ModelCallOutcome::SettlementLost)
    }
}
