// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scripted fault-matrix execution through the actual worker's injected session seam.

use super::{SessionExecutionForProbe, SessionFactoryForProbe};
use crate::model::wire::trial::identity::TrialKey;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::SessionCancel;
use futures::future::LocalBoxFuture;
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

/// The scripted driver's per-task plan (tests only).
#[derive(Clone, Debug, Default)]
pub struct ScriptedSessions {
    /// Commands per task, dispatched as `bash` calls in order.
    pub commands: BTreeMap<String, Vec<String>>,
    /// A per-task stop that replaces `Submitted` (a provider failure).
    pub stops: BTreeMap<String, AgentStopReason>,
}

struct ScriptedSession {
    key: TrialKey,
    commands: Vec<String>,
    stop: Option<AgentStopReason>,
    rows: RefCell<Vec<Vec<u8>>>,
}

impl SessionFactoryForProbe for ScriptedSessions {
    fn open(&self, key: &TrialKey, task: &BoundHarborTask) -> Box<dyn SessionExecutionForProbe> {
        Box::new(ScriptedSession {
            key: key.clone(),
            commands: self
                .commands
                .get(&task.manifest.name)
                .cloned()
                .unwrap_or_default(),
            stop: self.stops.get(&task.manifest.name).copied(),
            rows: RefCell::new(Vec::new()),
        })
    }
}

impl SessionExecutionForProbe for ScriptedSession {
    fn run<'a>(
        &'a mut self,
        dispatcher: Rc<dyn ToolDispatcher>,
        cancel: &'a SessionCancel,
    ) -> LocalBoxFuture<'a, AgentOutcome> {
        Box::pin(async move {
            let Self {
                key,
                commands,
                stop,
                rows,
            } = self;
            let latch = &cancel.stop;
            let mut counters = AgentCounters::default();
            let mut final_stop = stop.unwrap_or(AgentStopReason::Submitted);
            for (index, command) in commands.iter().enumerate() {
                // The fault matrix's harness-defect injection.
                assert_ne!(command, "panic", "scripted harness panic");
                counters.model_calls += 1;
                counters.tool_calls += 1;
                rows.borrow_mut().push(
                    serde_json::to_vec(&serde_json::json!({
                        "x_correlation_id": key.to_string(),
                        "turn_index": index,
                        "metrics": {},
                    }))
                    .expect("serializes"),
                );
                let call = ToolCall {
                    call_id: aiperf_core::model::exchange::wire::ToolCallId::new(format!(
                        "c{index}"
                    ))
                    .expect("valid call id"),
                    name: "bash".to_owned(),
                    args: bytes::Bytes::from(
                        serde_json::to_vec(&serde_json::json!({ "command": command }))
                            .expect("serializes"),
                    ),
                };
                let outcome = dispatcher
                    .dispatch(
                        &call,
                        &ToolCallContext {
                            max_parallel_tool_calls:
                                aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                            planned_seq: None,
                            stop: latch,
                            timeout_ns: Some(60_000_000_000),
                        },
                    )
                    .await;
                if outcome.termination == ToolTermination::SandboxLost {
                    final_stop = AgentStopReason::SandboxLost;
                    break;
                }
            }
            AgentOutcome {
                stop: final_stop,
                ledger: AgentTimeLedger::default(),
                counters,
                trajectory: None,
                submit_call: None,
                child_fault: None,
            }
        })
    }

    fn finish(self: Box<Self>) -> Vec<Vec<u8>> {
        self.rows.into_inner()
    }
}
