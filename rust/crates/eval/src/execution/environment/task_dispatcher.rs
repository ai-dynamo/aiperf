// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native tools over the shared task runtime. This adapter owns neither command
//! registration nor cleanup: a poll obtains the runtime's original session, and
//! dropping any await leaves its command in the runtime's custody.

#[cfg(test)]
mod tests;

use std::{rc::Rc, time::Duration};

use crate::execution::{
    Deadline,
    task_runtime::{TaskCommandSession, TaskRuntime},
};
use crate::model::wire::task::protocol::{
    CommandPurpose, InstallRequest, MemberKind, TransferMember,
};
use crate::model::wire::task::runtime::{
    CommandObservation, CommandState, SettlementCause, TaskRuntimeError,
};
use aiperf_core::clock::Clock;
use aiperf_core::model::agent::tool::DenyReason;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolOutcome;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use async_trait::async_trait;
use bytes::Bytes;
use sha2::{Digest, Sha256};

use crate::execution::environment::observation_window::{
    BashArgs, command_observation_window, parse_bash_args,
};
use crate::execution::environment::sandbox_commands::{
    FIXED_COMMAND_ENVIRONMENT, STAGED_PAYLOAD_PATH, TERMINAL_BASH_TOOL, label_line,
    merge_streams_bounded, polled_body, polled_termination, staged_tool_command_at,
};

const COMMAND_ADMISSION: Duration = Duration::from_secs(60);

/// What the observation renderer needs beyond the observation itself: which
/// command generation this is, whether its block carries the label, whether the
/// runtime confirmed the start, and the bounded window. These four travel
/// together through every observation, so they travel as one value.
#[derive(Clone, Copy)]
struct ObservationContext {
    /// The command's deterministic generation label.
    label: u64,
    /// Whether the block carries its label.
    labelled: bool,
    /// Whether the runtime has confirmed the command started.
    has_started: bool,
    /// The bounded observation window.
    wait: Duration,
}

#[derive(Clone, Copy)]
enum ObservationView {
    DiagnosticTerminal,
    /// The model-visible bounded view carrying the producer's actual planned
    /// record identity. `None` is a manual/terminal caller: no identity is
    /// fabricated, and a genuine cut then refuses the observation.
    SemanticBounded {
        planned_seq: Option<u64>,
    },
}

/// Shell/editor dispatch into one guarded shared task runtime.
///
/// The trial must finish Harness setup and activate the runtime exactly once
/// before handing this dispatcher to an agent. The runtime alone admits phases,
/// enforces live deadlines and mints pre-freeze quiescence evidence.
pub struct TaskToolDispatcher {
    task: Rc<TaskRuntime>,
    clock: Rc<dyn Clock>,
    max_observation_bytes: usize,
}

impl TaskToolDispatcher {
    /// Compose the adapter without changing the task's authored execution context.
    pub fn new(task: Rc<TaskRuntime>, clock: Rc<dyn Clock>, max_observation_bytes: usize) -> Self {
        Self {
            task,
            clock,
            max_observation_bytes,
        }
    }

    fn outcome(
        &self,
        call: &ToolCall,
        termination: ToolTermination,
        output: Bytes,
        raw_output_bytes: u64,
        started: i64,
    ) -> ToolOutcome {
        ToolOutcome {
            call_id: call.call_id.clone(),
            termination,
            output,
            raw_output_bytes,
            duration_ns: self.clock.now_ns().saturating_sub(started).max(0) as u64,
        }
    }

    fn interrupted(&self, call: &ToolCall, started: i64) -> ToolOutcome {
        self.outcome(call, ToolTermination::Interrupted, Bytes::new(), 0, started)
    }

    fn lost(&self, call: &ToolCall, message: &str, started: i64) -> ToolOutcome {
        // Only content-free diagnostics cross the task-error boundary.
        let output = Bytes::copy_from_slice(message.as_bytes());
        self.outcome(
            call,
            ToolTermination::SandboxLost,
            output.clone(),
            output.len() as u64,
            started,
        )
    }

    /// The command failed beneath the session without identity loss — for
    /// example a container mid-restart, where the runtime's restart-following
    /// re-binds the next command (Harbor by-name exec parity). Only true
    /// generation loss ([`TaskRuntimeError::Identity`]) is session-terminal;
    /// every other task error fails this one call as an ordinary failed
    /// command: the docker exec daemon-level failure code with the
    /// content-free diagnostic.
    fn failed(&self, call: &ToolCall, message: &str, started: i64) -> ToolOutcome {
        let output = Bytes::copy_from_slice(message.as_bytes());
        self.outcome(
            call,
            ToolTermination::Exited { code: 125 },
            output.clone(),
            output.len() as u64,
            started,
        )
    }

    fn active(&self, call: &ToolCall, started: i64) -> ToolOutcome {
        let output = Bytes::from_static(b"The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first.");
        self.outcome(
            call,
            ToolTermination::Denied {
                reason: DenyReason::CommandActive,
            },
            output.clone(),
            output.len() as u64,
            started,
        )
    }

    /// The model-visible label is the session's deterministic counter, never
    /// the wire identity: the start-frame nonce must not reach model-visible
    /// bytes. `command_id` is retained for the provenance the output carries.
    fn observed(
        &self,
        call: &ToolCall,
        observation: CommandObservation,
        command_id: &str,
        observation_context: ObservationContext,
        cx: &ToolCallContext<'_>,
        started: i64,
    ) -> ToolOutcome {
        let ObservationContext {
            label,
            labelled,
            has_started,
            wait,
        } = observation_context;
        // Only the internal terminal launcher waits beyond an observation
        // window; every other tool reports its bounded window.
        let terminal = call.name == TERMINAL_BASH_TOOL;
        let view = if terminal {
            ObservationView::DiagnosticTerminal
        } else {
            ObservationView::SemanticBounded {
                planned_seq: cx.planned_seq,
            }
        };
        let wait = if terminal {
            cx.timeout_ns.map(Duration::from_nanos).unwrap_or(wait)
        } else {
            wait
        };
        let after_ns = wait.as_nanos().min(u64::MAX as u128) as u64;
        let termination = match observation.state {
            CommandState::Running => ToolTermination::Running { after_ns },
            CommandState::Exited { exit_code } => ToolTermination::Exited { code: exit_code },
            CommandState::Settled {
                cause: SettlementCause::Deadline,
                ..
            } => ToolTermination::TimedOut { after_ns },
            CommandState::Settled { .. } => ToolTermination::Interrupted,
        };
        let terminal = matches!(view, ObservationView::DiagnosticTerminal);
        let (is_diagnostic, planned_seq) = match view {
            ObservationView::DiagnosticTerminal => (true, None),
            ObservationView::SemanticBounded { planned_seq } => (false, planned_seq),
        };
        let maximum = if terminal {
            usize::MAX
        } else {
            self.max_observation_bytes
        };
        let (output, _, cut) =
            merge_streams_bounded(&observation.stdout, &observation.stderr, maximum);
        let output = match self.task.retain_tool_output(
            planned_seq,
            call.call_id.as_str(),
            command_id,
            &output,
            cut.as_slice(),
            is_diagnostic,
        ) {
            Ok(output) => output,
            Err(error) => return self.lost(call, &error.to_string(), started),
        };
        // Every block is labelled when the poll can return more than one
        // command, so the model can correlate a later `bash_poll` block with
        // the call that started it — and each carries its own exit code,
        // because a poll's aggregate termination can only report one of
        // several commands and would otherwise lose a sibling's failure
        // entirely. A single-command poll at the serial default keeps its bytes
        // as the reference-comparable protocol produced them.
        // A command that has not received its Started handshake is not
        // established as running. The rendered `<status>` says it is still
        // running, which is stronger than the runtime proved, so the output
        // says plainly that the window is still open. This is an honesty fix,
        // not a concurrency one, so it applies at every policy. It goes AFTER
        // the label: the head summary is built from each block's first line, so
        // a line in front of the label would hide the block's number and
        // status from it.
        let output = if !has_started && matches!(termination, ToolTermination::Running { .. }) {
            let mut pending = output;
            pending.extend_from_slice(b"\n[pending] the command start is not yet confirmed; this is an admission and observation window, not proof of execution");
            pending
        } else {
            output
        };
        let output = if labelled {
            let mut labelled = label_line(label, &termination).into_bytes();
            labelled.extend_from_slice(&output);
            labelled
        } else {
            output
        };
        self.outcome(
            call,
            termination,
            Bytes::from(output),
            observation.raw_output_bytes,
            started,
        )
    }
}

#[async_trait(?Send)]
impl ToolDispatcher for TaskToolDispatcher {
    fn supports(&self, tool: &str) -> bool {
        matches!(
            tool,
            "bash" | "bash_poll" | "str_replace_editor" | TERMINAL_BASH_TOOL
        )
    }

    async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
        let started = self.clock.now_ns();
        if cx.stop.token().is_cancelled() {
            return self.interrupted(call, started);
        }
        // Parsed once here and handed to staging below: only `bash` authors a
        // duration, and only `bash` and the terminal launcher carry a
        // `command`, so an editor or poll call is not decoded as one.
        let bash = (call.name == "bash")
            .then(|| parse_bash_args(&call.args))
            .flatten();
        let wait = command_observation_window(call, cx.timeout_ns, bash.as_ref());
        if call.name == "bash_poll" {
            if !serde_json::from_slice::<serde_json::Value>(&call.args)
                .is_ok_and(|value| value.as_object().is_some_and(|object| object.is_empty()))
            {
                return self.lost(call, "invalid bash_poll arguments", started);
            }
            // Live commands, plus any settled command whose terminal result the
            // model has not yet been shown. A settled sibling is therefore
            // delivered exactly once, and no poll ever re-reports a result the
            // model has already seen as if it were current. When that set is
            // empty there is genuinely nothing to poll.
            //
            // Both sets are agent-only: a Harness probe shares the pool but is
            // never the model's to see.
            let mut sessions = self.task.live_agent_sessions();
            sessions.extend(self.task.undelivered_sessions());
            if sessions.is_empty() {
                // A drop is reported here too: this is exactly the poll a model
                // makes after a loss, and returning before reading the count
                // would keep the loss silent in the one case it matters.
                let dropped = self.task.take_dropped_owed();
                let output = if dropped > 0 {
                    Bytes::from(format!(
                        "[dropped] {dropped} settled command result(s) were discarded before you observed them; the pool was full and every settled command was a result you had not yet seen\nThere is no running command to poll."
                    ))
                } else {
                    Bytes::from_static(b"There is no running command to poll.")
                };
                return self.outcome(
                    call,
                    ToolTermination::Exited { code: 2 },
                    output.clone(),
                    output.len() as u64,
                    started,
                );
            }
            // Every block is labelled when the poll can return more than one,
            // whatever the policy: the head summary is built from the blocks'
            // own labels, so an unlabelled block would garble it and let one
            // command's exit code be attributed to another. At the serial
            // default a poll can still return two — a settled result still owed
            // to the model beside a live command.
            let labelled = cx.max_parallel_tool_calls.get() > 1 || sessions.len() > 1;
            // Observe every command on the same clock. A sequential loop would
            // let N live commands multiply the poll's wait window by N, so a
            // poll would no longer be bounded by the 60 s the prompt promises.
            let observed =
                futures::future::join_all(sessions.into_iter().map(|session| {
                    self.observe_session(call, session, labelled, wait, cx, started)
                }))
                .await;
            return self.polled(call, observed, wait, started);
        }
        let labelled = cx.max_parallel_tool_calls.get() > 1;
        match self.start_command(call, cx, bash.as_ref(), started).await {
            Ok(session) => {
                self.observe_session(call, session, labelled, wait, cx, started)
                    .await
            }
            Err(outcome) => outcome,
        }
    }
}

impl TaskToolDispatcher {
    /// Whether the session's concurrency policy is already saturated.
    ///
    /// At the serial default this is true whenever any command is live, which
    /// reproduces the reference harness's `Denied{CommandActive}` refusal
    /// exactly; above it, only once that many are live.
    fn at_command_limit(&self, policy: usize) -> bool {
        self.task.live_command_count() >= policy
    }

    /// Admit and start one non-poll command, or answer it without starting
    /// anything. The refusal outcomes are returned as `Err` so the caller can
    /// hand them straight back to the runner.
    async fn start_command(
        &self,
        call: &ToolCall,
        cx: &ToolCallContext<'_>,
        bash: Option<&BashArgs>,
        started: i64,
    ) -> Result<TaskCommandSession, ToolOutcome> {
        let policy = cx.max_parallel_tool_calls.get();
        let terminal = call.name == TERMINAL_BASH_TOOL;
        let requested = cx.timeout_ns.map(Duration::from_nanos);
        if self.at_command_limit(policy) {
            // A command whose driver failed without proven settlement
            // keeps its slot fenced until the identity gate proves the
            // lineage dead (a followed restart kills the container's
            // processes). Re-proof first: a followed restart releases the
            // slot for this command; anything else keeps the denial.
            let admission = Deadline::from_timeout(self.clock.clone(), COMMAND_ADMISSION);
            match self.task.reprove_failed_command(&admission).await {
                Ok(()) => {}
                Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => {
                    return Err(self.failed(call, &error.to_string(), started));
                }
                Err(error) => return Err(self.lost(call, &error.to_string(), started)),
            }
            if self.at_command_limit(policy) {
                return Err(self.active(call, started));
            }
        }
        // Concurrent starts must never share one staged path. The runtime
        // installs the payload and then starts the command, so a second install
        // into the same file could overwrite the first command's payload before
        // its shell sources it. The attempt-wide planned sequence is this
        // invocation's own identity and is a u64, so it is path-safe; a manual
        // or terminal caller has no sequence and runs sequentially, so it keeps
        // the fixed path.
        let staged = match cx.planned_seq {
            Some(seq) => format!("{STAGED_PAYLOAD_PATH}-{seq}"),
            None => STAGED_PAYLOAD_PATH.to_owned(),
        };
        let Some((bootstrap, payload)) =
            staged_tool_command_at(&call.name, &call.args, &staged, bash)
        else {
            return Err(self.lost(call, "agent tool call arguments failed validation", started));
        };
        // Canceled staging remains in that same runtime-owned command slot.
        let Some((root, path)) = staged.rsplit_once('/') else {
            return Err(self.lost(call, "invalid staged payload location", started));
        };
        let context = match self.task.command_context() {
            Ok(context) => context,
            Err(error) => return Err(self.lost(call, &error.to_string(), started)),
        };
        let install = InstallRequest {
            replace_directories: Vec::new(),
            root: root.to_owned(),
            uid: context.uid,
            gid: context.gid,
            members: vec![TransferMember {
                path: path.to_owned(),
                kind: MemberKind::File,
                mode: 0o644,
                length: payload.len() as u64,
                sha256: Sha256::digest(&payload).into(),
            }],
        };
        let mut command = match self.task.command(
            CommandPurpose::Agent,
            vec!["/bin/sh".to_owned(), "-lc".to_owned(), bootstrap],
        ) {
            Ok(command) => command,
            Err(error) => return Err(self.lost(call, &error.to_string(), started)),
        };
        for (name, value) in FIXED_COMMAND_ENVIRONMENT {
            command
                .environment
                .insert(name.to_owned(), value.to_owned());
        }
        if terminal {
            // The original runtime owns execution deadlines and independent
            // settlement; a positive authored allowance needs no fixed floor.
            // An absent authored wall deadline does not invent a remote
            // lifetime. Admission, observation and cancellation stay bounded.
            command.lifetime = requested;
        }
        let admission = Deadline::from_timeout(
            self.clock.clone(),
            if terminal {
                requested.map_or(COMMAND_ADMISSION, |limit| limit.min(COMMAND_ADMISSION))
            } else {
                COMMAND_ADMISSION
            },
        );
        let start = self.task.start_staged(
            command,
            install,
            Box::new(std::io::Cursor::new(payload)),
            &admission,
        );
        tokio::pin!(start);
        let result = tokio::select! {
            biased;
            result = &mut start => result,
            () = cx.stop.token().cancelled() => return Err(self.interrupted(call, started)),
        };
        match result {
            Ok(session) => Ok(session),
            // A start that fails after registration leaves a record the model
            // can never receive a result for. The runtime marks that exact
            // record delivered before returning the error, so the dispatcher
            // must not try: it does not know which record it was, and picking
            // "the newest" would suppress a concurrent sibling's result.
            Err(TaskRuntimeError::NotStartedDeadline) => Err(self.interrupted(call, started)),
            Err(TaskRuntimeError::Busy) => Err(self.active(call, started)),
            // A replaced generation is unproven termination: container loss.
            // Transient transport/uncertain failures — including a
            // same-generation target caught mid-restart — fail this one
            // command; the next command re-binds through the runtime's
            // restart following. Harness-phase violations stay terminal.
            Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => {
                Err(self.failed(call, &error.to_string(), started))
            }
            Err(error) => Err(self.lost(call, &error.to_string(), started)),
        }
    }

    /// Hand one observed outcome back, marking its command delivered once the
    /// result is terminal: the model has now seen it, so no later poll
    /// re-reports it as current. A still-running observation is not terminal
    /// and stays pollable.
    fn deliver(
        &self,
        command_id: &str,
        label: u64,
        labelled: bool,
        outcome: ToolOutcome,
    ) -> ToolOutcome {
        if !matches!(outcome.termination, ToolTermination::Running { .. }) {
            self.task.mark_command_delivered(command_id);
        }
        // An outcome that did not go through `observed` — an interruption, a
        // failure, a lost sandbox — still needs its label, or a multi-block
        // poll's head summary would read its raw text in place of a number and
        // a disposition, and the block itself would be unattributable.
        if !labelled || outcome.output.starts_with(b"[command ") {
            return outcome;
        }
        let mut output = label_line(label, &outcome.termination).into_bytes();
        output.extend_from_slice(&outcome.output);
        ToolOutcome {
            output: Bytes::from(output),
            ..outcome
        }
    }

    /// Observe one command for `wait`, returning its outcome.
    async fn observe_session(
        &self,
        call: &ToolCall,
        mut session: TaskCommandSession,
        labelled: bool,
        wait: Duration,
        cx: &ToolCallContext<'_>,
        started: i64,
    ) -> ToolOutcome {
        let terminal = call.name == TERMINAL_BASH_TOOL;
        // Captured before the observation borrows the session mutably.
        let session_label = session.label();
        loop {
            let command_id = session.command_id().to_owned();
            // Semantic observations keep task values visible to the model and
            // register their head/tail cuts into the trial's persistence
            // scope; the driver-private terminal keeps the protected diagnostic
            // transcript view and never registers producer provenance. The
            // observation future is scoped so its session borrow ends before
            // a failed command's partial snapshot is taken below.
            let result = {
                let observe = if terminal {
                    session.observe_diagnostic(wait)
                } else {
                    session.observe(wait)
                };
                tokio::pin!(observe);
                tokio::select! {
                    biased;
                    result = &mut observe => result,
                    () = cx.stop.token().cancelled() => {
                        return self.deliver(&command_id, session_label, labelled, self.interrupted(call, started));
                    }
                }
            };
            let observation = match result {
                Ok(observation) => observation,
                // A replaced generation beneath a live command is container
                // loss; a mid-command helper death (transport/uncertain)
                // fails only this command, retaining whatever partial output
                // the command produced.
                Err(error) if error == TaskRuntimeError::Transport || error.is_uncertain() => {
                    let mut observation = match session.partial_observation(terminal) {
                        Ok(observation) => observation,
                        Err(_) => {
                            return self.deliver(
                                &command_id,
                                session_label,
                                labelled,
                                self.failed(call, &error.to_string(), started),
                            );
                        }
                    };
                    // A failed command without a proven terminal reports the
                    // docker exec daemon-level failure code with its partial
                    // output; a proven terminal still fails: its streamed
                    // input or transfer was refused.
                    observation.state = CommandState::Exited { exit_code: 125 };
                    let message = error.to_string();
                    if !message.is_empty() {
                        observation
                            .stderr
                            .extend_from_slice(format!("\n{message}").as_bytes());
                    }
                    return self.deliver(
                        &command_id,
                        session_label,
                        labelled,
                        self.observed(
                            call,
                            observation,
                            &command_id,
                            ObservationContext {
                                label: session_label,
                                labelled,
                                has_started: session.has_started(),
                                wait,
                            },
                            cx,
                            started,
                        ),
                    );
                }
                // A command proven never to have started is not a lost sandbox.
                // Its driver failed before any Start, so nothing was left
                // running, and the runtime already recorded the generation as
                // `NotStarted`. Reporting `SandboxLost` here would fabricate a
                // terminal condition — the runner answers it by firing the batch
                // stop and ending the whole session — for a command that never
                // ran. Concurrent polls make this reachable: a poll can capture
                // a sibling mid-start whose admission then expires.
                Err(TaskRuntimeError::NotStartedDeadline) => {
                    return self.deliver(
                        &command_id,
                        session_label,
                        labelled,
                        self.interrupted(call, started),
                    );
                }
                Err(error) => {
                    return self.deliver(
                        &command_id,
                        session_label,
                        labelled,
                        self.lost(call, &error.to_string(), started),
                    );
                }
            };
            // Only the internal terminal launcher waits beyond an observation
            // window. Native tools return Running without stopping anything.
            if !terminal || observation.state != CommandState::Running {
                return self.deliver(
                    &command_id,
                    session_label,
                    labelled,
                    self.observed(
                        call,
                        observation,
                        &command_id,
                        ObservationContext {
                            label: session_label,
                            labelled,
                            has_started: session.has_started(),
                            wait,
                        },
                        cx,
                        started,
                    ),
                );
            }
        }
    }

    /// Fold several per-command poll observations into the one outcome the
    /// `bash_poll` call answers with.
    ///
    /// A single observed command keeps its bytes exactly as a single-command
    /// poll produced them, so the common case is unchanged. With several, each
    /// block already names its own generation (the observation carries the
    /// label whenever more than one command can be live) and the aggregate
    /// termination is honest about the worst case: still running, then timed
    /// out, then interrupted, then the first non-zero exit code — 0 means every
    /// observed command exited 0, never that one particular command did.
    fn polled(
        &self,
        call: &ToolCall,
        observed: Vec<ToolOutcome>,
        wait: Duration,
        started: i64,
    ) -> ToolOutcome {
        let after_ns = wait.as_nanos().min(u64::MAX as u128) as u64;
        let termination = polled_termination(&observed, after_ns);
        // A settled result the pool had to drop is stated, never silent: the
        // model is told it missed something rather than being left to assume
        // the poll is complete. This accounting is the task route's alone —
        // the sandbox route's retained pool cannot reach the state that
        // produces it.
        let dropped = self.task.take_dropped_owed();
        let (body, raw_output_bytes) = polled_body(&observed);
        let output = if dropped > 0 {
            let mut output = format!("[dropped] {dropped} settled command result(s) were discarded before you observed them; the pool was full and every settled command was a result you had not yet seen\n").into_bytes();
            output.extend_from_slice(&body);
            output
        } else {
            body
        };
        self.outcome(
            call,
            termination,
            Bytes::from(output),
            raw_output_bytes,
            started,
        )
    }
}
