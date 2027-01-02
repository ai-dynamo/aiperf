// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tool-call values: the invocation, its termination, deny reasons and outcome.
//!
//! The dispatch contract (`ToolDispatcher`) and the cancellation latch stay in
//! `aiperf_workloads::agent::api`; this module owns only the values they carry.

use bytes::Bytes;
use serde::{Deserialize, Serialize};

use crate::model::exchange::wire::ToolCallId;

/// One tool invocation to dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// The invocation identity, echoed by the outcome and the tool-result
    /// message.
    pub call_id: ToolCallId,
    /// The tool name (a catalog entry, or a built-in the runner intercepts).
    pub name: String,
    /// The provider's verbatim JSON argument text.
    pub args: Bytes,
}

/// How one tool call terminated. All durations are nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolTermination {
    /// The command exited with a code (a timeout is never reported this way).
    Exited {
        /// The process exit code.
        code: i32,
    },
    /// The command hit its deadline after proven process-group termination;
    /// this is an observation, never a session terminal.
    TimedOut {
        /// The deadline that fired.
        after_ns: u64,
    },
    /// The observation wait ended while the supervised command remains live.
    /// No exit code or process termination is asserted; a later poll observes
    /// the same command. This outcome is nonterminal for the agent session.
    Running {
        /// The observation window that elapsed.
        after_ns: u64,
    },
    /// The call was denied before execution.
    Denied {
        /// Why the call was denied.
        reason: DenyReason,
    },
    /// The harness answered the call with a confirmation prompt instead of
    /// executing or settling it: the shell presets' submit double-confirm
    /// (pinned Harbor `bf991e49`) answers the first `submit`
    /// of a streak this way, and the playback continues — only a later,
    /// confirmed `submit` settles `Exited{0}`. No process ran and no exit is
    /// claimed; the recorded output is the confirmation observation.
    ConfirmationAnswered,
    /// The call was interrupted by the session's stop latch.
    Interrupted,
    /// The sandbox was lost beneath the call.
    SandboxLost,
}

impl<'de> Deserialize<'de> for ToolTermination {
    /// Externally tagged and strict: unit variants in their canonical string
    /// form, data variants as a single-key object whose payload denies unknown
    /// fields. The derived unit route would also accept `{"interrupted":
    /// null}`, which the schema forbids.
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ExitedPayload {
            code: i32,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TimedOutPayload {
            after_ns: u64,
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct DeniedPayload {
            reason: DenyReason,
        }

        struct TerminationVisitor;

        impl<'de> serde::de::Visitor<'de> for TerminationVisitor {
            type Value = ToolTermination;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter
                    .write_str("a tool termination: a unit variant string or one variant object")
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match value {
                    "confirmation_answered" => Ok(ToolTermination::ConfirmationAnswered),
                    "interrupted" => Ok(ToolTermination::Interrupted),
                    "sandbox_lost" => Ok(ToolTermination::SandboxLost),
                    _ => Err(E::custom("unknown tool termination")),
                }
            }

            fn visit_string<E>(self, value: String) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                self.visit_str(&value)
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let key = map
                    .next_key::<String>()?
                    .ok_or_else(|| serde::de::Error::custom("empty termination object"))?;
                let value = match key.as_str() {
                    "exited" => {
                        let payload: ExitedPayload = map.next_value()?;
                        ToolTermination::Exited { code: payload.code }
                    }
                    "timed_out" => {
                        let payload: TimedOutPayload = map.next_value()?;
                        ToolTermination::TimedOut {
                            after_ns: payload.after_ns,
                        }
                    }
                    "running" => {
                        let payload: TimedOutPayload = map.next_value()?;
                        ToolTermination::Running {
                            after_ns: payload.after_ns,
                        }
                    }
                    "denied" => {
                        let payload: DeniedPayload = map.next_value()?;
                        ToolTermination::Denied {
                            reason: payload.reason,
                        }
                    }
                    _ => return Err(serde::de::Error::custom("unknown tool termination")),
                };
                if map.next_key::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(serde::de::Error::custom(
                        "a termination object holds exactly one variant",
                    ));
                }
                Ok(value)
            }
        }

        deserializer.deserialize_any(TerminationVisitor)
    }
}

/// Why a tool call was denied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DenyReason {
    /// The call arrived after the built-in `submit` call in the same turn.
    AfterSubmit,
    /// Another supervised command is live; poll it before launching new work.
    CommandActive,
    /// A built-in `delegate` call at a session whose remaining delegation
    /// depth (`children.max_depth`) is zero.
    ChildDepth,
    /// A built-in `delegate` call beyond the session's `children.max_total`.
    ChildTotal,
    /// A built-in `delegate` call at a session whose `children.max_live` is
    /// zero, so no child may ever be live.
    ChildLive,
    /// A built-in `delegate` call whose carve left a bounded budget (model
    /// calls, tool calls, a token budget, or wall/working time) at zero once
    /// the live siblings' grants were reserved.
    ChildBudget,
}

crate::model::agent::serde_util::strict_unit_enum!(
    DenyReason,
    "deny reason",
    "after_submit" => DenyReason::AfterSubmit,
    "command_active" => DenyReason::CommandActive,
    "child_depth" => DenyReason::ChildDepth,
    "child_total" => DenyReason::ChildTotal,
    "child_live" => DenyReason::ChildLive,
    "child_budget" => DenyReason::ChildBudget,
);

/// The terminal outcome of one tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutcome {
    /// The invocation this outcome answers.
    pub call_id: ToolCallId,
    /// How the call terminated.
    pub termination: ToolTermination,
    /// The (bounded, redacted per environment policy) output payload.
    pub output: Bytes,
    /// The payload size before bounding.
    pub raw_output_bytes: u64,
    /// Wall duration of the call.
    pub duration_ns: u64,
}
