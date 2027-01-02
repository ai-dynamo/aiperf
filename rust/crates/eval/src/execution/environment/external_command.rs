// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! One external agent command, run as the trial's Agent stage.
//!
//! The command is one terminal exec in the open task through the same
//! tool dispatcher used by native tools (the non-catalogued
//! `bash_terminal` route), so it inherits every landed Agent-stage
//! guarantee: the task workdir and agent user, the task's literal agent
//! environment (plus `OPENAI_BASE_URL` for a keyless binding), the per-call
//! command authority, and, when a wall limit is authored, a deadline capped
//! `COMMAND_TERMINATION_RESERVE`
//! before the trial's wall stop so a long command times out with a proven
//! termination (exit 124) and the container survives for the freeze. The
//! argv is single-quoted word by word behind `exec`; no argument byte is
//! shell-interpreted.
//!
//! An external agent has no `submit` tool: its command's exit is its
//! submission. Any exit, zero or not, is verified, as Harbor verifies after
//! any agent exit (`_run_agent` records
//! `AgentTimeoutError` and `NonZeroAgentExitCodeError`, then `run` proceeds
//! to `_run_verifier`); the exit code is recorded beside the stop. A command
//! that outlives its window is the wall limit, also verified — as is one
//! whose remaining window was too small to start and prove a termination
//! (the call waits out the wall with the container intact). The dispatcher
//! supplies retained merged output and its byte count. Without original
//! per-stream evidence, output completeness remains unknown, not no-loss.

use crate::capture::shell::shell_command;
use std::rc::Rc;
use std::time::Duration;

use crate::model::wire::external_agent::ExternalTermination;
use aiperf_core::clock::Clock;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimitKind;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentOutcome;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;

use crate::execution::environment::sandbox_commands::terminal_command_window;

/// The call id the external command's one exec carries.
const EXTERNAL_CALL_ID: &str = "external-agent";

/// The external command's terminal.
#[derive(Clone, Debug)]
pub struct ExternalCommandOutcome {
    /// The lifecycle's agent outcome: `Submitted` for any exit,
    /// `Limit{WallTime}` for a timeout, `SandboxLost` otherwise. Counters are
    /// zero only because the type requires them; an external agent's model
    /// calls never pass through AIPerf, and the run reports its model
    /// metrics as absent, never as these zeros.
    pub outcome: AgentOutcome,
    /// How the command ended.
    pub termination: ExternalTermination,
    /// The command's merged output count reported by the dispatcher. Shared
    /// task sessions report the pre-retention count; the profile Docker
    /// terminal launcher reports its already-capped stream lengths.
    pub output_bytes: u64,
    /// Actual protected stream loss when observed by the original task session.
    /// Absence means this dispatcher path did not supply completeness evidence.
    pub output_loss: Option<crate::model::wire::task::protocol::CommandOutputLoss>,
    /// The retained (redacted) merged output, for the trial's agent
    /// transcript capture. The raw exec bounds each stream and redacts the
    /// provider's secret environment before the terminal launcher merges.
    pub output: bytes::Bytes,
}

impl ExternalCommandOutcome {
    /// The observed nonzero exit or wall limit, independent of verification.
    /// Exit codes alone do not prove launch failure or model attribution.
    /// Typed dispatcher failures and caller cancellation stay hard.
    pub fn ordinary_failure(
        &self,
    ) -> Option<crate::model::wire::trial::record::OrdinaryAgentFailure> {
        use crate::model::wire::trial::record::OrdinaryAgentFailure;
        use crate::model::wire::trial::record::OrdinaryAgentFailureKind;
        use crate::model::wire::trial::record::StageFailure;
        use crate::model::wire::trial::stage::TrialStage;
        let (kind, reason) = match self.termination {
            ExternalTermination::Exited { code: 0 }
            | ExternalTermination::Cancelled { .. }
            | ExternalTermination::SandboxLost => return None,
            ExternalTermination::Exited { code } => (
                OrdinaryAgentFailureKind::OrdinaryExit,
                format!("installed agent command exited with status {code}"),
            ),
            ExternalTermination::WallTime => (
                OrdinaryAgentFailureKind::Timeout,
                "installed agent command exceeded its wall window".to_owned(),
            ),
        };
        Some(OrdinaryAgentFailure {
            kind,
            failure: StageFailure {
                stage: TrialStage::Agent,
                reason,
                admission: None,
            },
        })
    }
}

/// Runs `argv` once through `dispatcher`. With `Some(wall_ns)` of Agent
/// budget, the exec's requested deadline is capped
/// `COMMAND_TERMINATION_RESERVE`
/// before the wall so the command's own proven termination (exit 124, the
/// container kept) completes before the wall stop can interrupt the exec — an
/// interrupted exec's cancellation cleanup removes the container and loses
/// the trial's work. The latch at `wall_ns` remains the backstop that
/// releases the call if the exec path ever wedges. With less than
/// `MIN_COMMAND_WINDOW`
/// of window after the reserve, no command starts:
/// the call waits out the wall and reports the wall limit with the container
/// intact. With `None` (an untimed trial: no authored or operator wall
/// deadline), no remote command lifetime or wall timer is introduced. The
/// caller's cancellation latch remains live in either case; shared dispatcher
/// admission and each observation window remain bounded.
#[expect(
    clippy::expect_used,
    reason = "invariant: EXTERNAL_CALL_ID is a constant valid tool-call id"
)]
pub async fn run_external_command(
    dispatcher: Rc<dyn ToolDispatcher>,
    wall_ns: Option<u64>,
    argv: &[String],
    clock: &Rc<dyn Clock>,
    cancellation: &CancelLatch,
) -> ExternalCommandOutcome {
    let started_ns = clock.now_ns();
    let window = wall_ns.map(|wall| terminal_command_window(Duration::from_nanos(wall)));
    let outcome = match window {
        Some(None) => {
            let wall_ns = wall_ns.unwrap_or_default();
            // Too little window to run the command and prove its termination
            // before the wall: nothing starts, the call waits out the wall,
            // and the trial records the wall limit with the container kept
            // for the freeze (Harbor likewise verifies after the agent
            // timeout).
            let elapsed_ns = u64::try_from(clock.now_ns().saturating_sub(started_ns)).unwrap_or(0);
            tokio::select! {
                biased;
                () = cancellation.cancelled() => {},
                () = clock.clone().sleep(i64::try_from(wall_ns.saturating_sub(elapsed_ns)).unwrap_or(i64::MAX)) => {},
            }
            None
        }
        window => {
            let window = window.flatten();
            let call = ToolCall {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new(EXTERNAL_CALL_ID)
                    .expect("the external call id is a valid tool call id"),
                name: crate::execution::environment::sandbox_commands::TERMINAL_BASH_TOOL
                    .to_owned(),
                args: bytes::Bytes::from(
                    serde_json::json!({ "command": shell_command(argv) }).to_string(),
                ),
            };
            let latch = CancelLatch::new();
            let context = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &latch,
                timeout_ns: window
                    .map(|window| u64::try_from(window.as_nanos()).unwrap_or(u64::MAX)),
            };
            let dispatch = dispatcher.dispatch(&call, &context);
            tokio::pin!(dispatch);
            let wall = async {
                match wall_ns {
                    Some(wall) => {
                        clock
                            .clone()
                            .sleep(i64::try_from(wall).unwrap_or(i64::MAX))
                            .await
                    }
                    None => std::future::pending::<()>().await,
                }
            };
            Some(tokio::select! {
                biased;
                () = cancellation.cancelled() => {
                    if let Some(source) = cancellation.source() {
                        latch.fire(source);
                    }
                    dispatch.await
                }
                outcome = dispatch.as_mut() => outcome,
                () = wall => {
                    latch.fire(CancelSource::WallTime);
                    dispatch.await
                }
            })
        }
    };
    let (termination, output_bytes, output) = match outcome {
        None => (ExternalTermination::WallTime, 0, bytes::Bytes::new()),
        Some(outcome) => {
            let termination = match outcome.termination {
                // A settled exit carries no launch-vs-authored distinction:
                // 126/127 can be deliberate agent exits too. Actual dispatch
                // failures arrive through the separate hard variants below.
                ToolTermination::Exited { code } => ExternalTermination::Exited { code },
                ToolTermination::TimedOut { .. } | ToolTermination::Interrupted => {
                    ExternalTermination::WallTime
                }
                // The external launcher requires terminal execution, never a
                // native observation window. A Running result is a
                // policy/protocol fault, as is a confirmation answer (the
                // runner's submit double-confirm intercepts before dispatch,
                // so one never legitimately reaches this path).
                ToolTermination::Running { .. }
                | ToolTermination::Denied { .. }
                | ToolTermination::ConfirmationAnswered
                | ToolTermination::SandboxLost => ExternalTermination::SandboxLost,
            };
            (termination, outcome.raw_output_bytes, outcome.output)
        }
    };
    let termination = match cancellation.source() {
        Some(source) => ExternalTermination::Cancelled { source },
        None => termination,
    };
    let stop = match termination {
        ExternalTermination::Cancelled { source } => AgentStopReason::Cancelled { source },
        ExternalTermination::Exited { .. } => AgentStopReason::Submitted,
        ExternalTermination::WallTime => AgentStopReason::Limit {
            limit: AgentLimitKind::WallTime,
        },
        ExternalTermination::SandboxLost => AgentStopReason::SandboxLost,
    };
    let wall_time_ns = u64::try_from(clock.now_ns().saturating_sub(started_ns)).unwrap_or(0);
    ExternalCommandOutcome {
        outcome: AgentOutcome {
            stop,
            ledger: AgentTimeLedger {
                wall_time_ns,
                ..AgentTimeLedger::default()
            },
            counters: AgentCounters::default(),
            trajectory: None,
            submit_call: None,
            // An external agent has no in-loop delegation: no child fault axis.
            child_fault: None,
        },
        termination,
        output_bytes,
        output_loss: None,
        output,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use aiperf_core::model::agent::tool::ToolOutcome;
    use async_trait::async_trait;

    use super::*;

    #[test]
    fn ordinary_failures_come_from_actual_command_terminations() {
        use crate::model::wire::trial::record::OrdinaryAgentFailureKind;
        let observed = |termination| ExternalCommandOutcome {
            outcome: AgentOutcome {
                stop: AgentStopReason::Submitted,
                ledger: Default::default(),
                counters: Default::default(),
                trajectory: None,
                submit_call: None,
                child_fault: None,
            },
            termination,
            output_bytes: 0,
            output_loss: None,
            output: bytes::Bytes::new(),
        };
        for code in [1, 17, 124, 126, 127, 137] {
            let failure = observed(ExternalTermination::Exited { code })
                .ordinary_failure()
                .unwrap();
            assert_eq!(failure.kind, OrdinaryAgentFailureKind::OrdinaryExit);
            assert!(failure.validate().is_ok());
            assert!(failure.failure.reason.ends_with(&format!("status {code}")));
        }
        assert_eq!(
            observed(ExternalTermination::WallTime)
                .ordinary_failure()
                .unwrap()
                .kind,
            OrdinaryAgentFailureKind::Timeout
        );
        for terminal in [
            ExternalTermination::Exited { code: 0 },
            ExternalTermination::SandboxLost,
            ExternalTermination::Cancelled {
                source: CancelSource::Operator,
            },
        ] {
            assert!(observed(terminal).ordinary_failure().is_none());
        }
    }

    #[test]
    fn the_argv_is_quoted_word_by_word_behind_exec() {
        let argv = [
            "python3".to_owned(),
            "-c".to_owned(),
            "print('a b'); $HOME `id`".to_owned(),
        ];
        assert_eq!(
            shell_command(&argv),
            r#"exec 'python3' '-c' 'print('\''a b'\''); $HOME `id`'"#
        );
        // The quoting round-trips through a real POSIX shell.
        let output = std::process::Command::new("/bin/sh")
            .args([
                "-c",
                &shell_command(&[
                    "printf".to_owned(),
                    "%s|".to_owned(),
                    "it's".to_owned(),
                    "$HOME".to_owned(),
                    "a b".to_owned(),
                ]),
            ])
            .output()
            .expect("run /bin/sh");
        assert_eq!(String::from_utf8_lossy(&output.stdout), "it's|$HOME|a b|");
    }

    /// A dispatcher returning one scripted termination and recording the
    /// call it saw.
    struct Scripted {
        termination: ToolTermination,
        seen: RefCell<Option<(String, Option<u64>)>>,
    }

    #[async_trait(?Send)]
    impl ToolDispatcher for Scripted {
        fn supports(&self, tool: &str) -> bool {
            tool == "bash"
        }

        async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
            *self.seen.borrow_mut() = Some((
                String::from_utf8(call.args.to_vec()).expect("utf-8 args"),
                cx.timeout_ns,
            ));
            ToolOutcome {
                call_id: call.call_id.clone(),
                termination: self.termination,
                output: bytes::Bytes::from_static(b"private"),
                raw_output_bytes: 7,
                duration_ns: 1,
            }
        }
    }

    async fn run_with(
        termination: ToolTermination,
    ) -> (ExternalCommandOutcome, String, Option<u64>) {
        let dispatcher = Rc::new(Scripted {
            termination,
            seen: RefCell::new(None),
        });
        let clock: Rc<dyn Clock> = crate::execution::environment::frozen_clock::FrozenClock::new();
        let ran = run_external_command(
            dispatcher.clone(),
            Some(30_000_000_000),
            &["run".to_owned(), "it".to_owned()],
            &clock,
            &CancelLatch::new(),
        )
        .await;
        let (args, timeout) = dispatcher
            .seen
            .borrow_mut()
            .take()
            .expect("dispatched once");
        (ran, args, timeout)
    }

    #[tokio::test]
    async fn an_untimed_wall_dispatches_with_no_deadline_and_no_backstop() {
        let dispatcher = Rc::new(Scripted {
            termination: ToolTermination::Exited { code: 0 },
            seen: RefCell::new(None),
        });
        let clock: Rc<dyn Clock> = crate::execution::environment::frozen_clock::FrozenClock::new();
        let ran = run_external_command(
            dispatcher.clone(),
            None,
            &["run".to_owned()],
            &clock,
            &CancelLatch::new(),
        )
        .await;
        assert_eq!(ran.outcome.stop, AgentStopReason::Submitted);
        assert_eq!(ran.termination, ExternalTermination::Exited { code: 0 });
        let (_, timeout) = dispatcher
            .seen
            .borrow_mut()
            .take()
            .expect("dispatched once");
        assert_eq!(timeout, None, "an untimed wall requests no deadline");
    }

    #[tokio::test]
    async fn ordinary_exits_are_submissions_carrying_their_code() {
        for code in [0, 1, 17, 124, 126, 127, 137] {
            let (ran, args, timeout) = run_with(ToolTermination::Exited { code }).await;
            assert_eq!(ran.outcome.stop, AgentStopReason::Submitted);
            assert!(ran.outcome.stop.needs_verification());
            assert_eq!(ran.termination, ExternalTermination::Exited { code });
            assert_eq!(ran.ordinary_failure().is_some(), code != 0);
            assert_eq!(ran.output_bytes, 7);
            assert_eq!(
                ran.output_loss, None,
                "dispatcher bytes are not protected completeness evidence"
            );
            assert_eq!(
                timeout,
                Some(15_000_000_000),
                "the request is capped the termination reserve before the wall"
            );
            let args: serde_json::Value = serde_json::from_str(&args).unwrap();
            assert_eq!(args["command"], "exec 'run' 'it'");
            assert!(ran.outcome.trajectory.is_none() && ran.outcome.submit_call.is_none());
        }
    }

    #[tokio::test]
    async fn typed_dispatch_failures_are_not_ordinary_exits() {
        for termination in [
            ToolTermination::SandboxLost,
            ToolTermination::Denied {
                reason: aiperf_core::model::agent::tool::DenyReason::CommandActive,
            },
            ToolTermination::Running { after_ns: 1 },
            ToolTermination::ConfirmationAnswered,
        ] {
            let (ran, _, _) = run_with(termination).await;
            assert_eq!(ran.termination, ExternalTermination::SandboxLost);
            assert_eq!(ran.outcome.stop, AgentStopReason::SandboxLost);
            assert!(!ran.outcome.stop.needs_verification());
            assert!(ran.ordinary_failure().is_none());
        }
    }

    #[tokio::test]
    async fn caller_cancellation_never_becomes_an_ordinary_exit_or_wall_limit() {
        for termination in [
            ToolTermination::Exited { code: 126 },
            ToolTermination::Exited { code: 127 },
            ToolTermination::Interrupted,
            ToolTermination::SandboxLost,
        ] {
            let dispatcher = Rc::new(Scripted {
                termination,
                seen: RefCell::new(None),
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::frozen_clock::FrozenClock::new();
            let cancellation = CancelLatch::new();
            cancellation.fire(CancelSource::Operator);
            let ran =
                run_external_command(dispatcher, None, &["run".to_owned()], &clock, &cancellation)
                    .await;
            assert_eq!(
                ran.termination,
                ExternalTermination::Cancelled {
                    source: CancelSource::Operator
                }
            );
            assert_eq!(
                ran.outcome.stop,
                AgentStopReason::Cancelled {
                    source: CancelSource::Operator
                }
            );
            assert!(!ran.outcome.stop.needs_verification());
            assert!(ran.ordinary_failure().is_none());
        }
    }

    #[tokio::test]
    async fn a_timeout_is_the_verified_wall_limit_and_a_lost_sandbox_is_not() {
        for termination in [
            ToolTermination::TimedOut { after_ns: 1 },
            ToolTermination::Interrupted,
        ] {
            let (ran, _, _) = run_with(termination).await;
            assert_eq!(ran.termination, ExternalTermination::WallTime);
            assert_eq!(
                ran.outcome.stop,
                AgentStopReason::Limit {
                    limit: AgentLimitKind::WallTime
                }
            );
            assert!(ran.outcome.stop.needs_verification());
        }
        let (ran, _, _) = run_with(ToolTermination::SandboxLost).await;
        assert_eq!(ran.termination, ExternalTermination::SandboxLost);
        assert_eq!(ran.outcome.stop, AgentStopReason::SandboxLost);
        assert!(!ran.outcome.stop.needs_verification());
    }

    /// With less than the reserve plus the minimum window left before the
    /// wall, no command starts: the call waits out the wall and reports the
    /// wall limit with the container intact (nothing ran, nothing to clean
    /// up).
    #[test]
    fn too_little_window_waits_out_the_wall_without_dispatching() {
        struct PanicsOnDispatch;

        #[async_trait(?Send)]
        impl ToolDispatcher for PanicsOnDispatch {
            fn supports(&self, _: &str) -> bool {
                true
            }

            async fn dispatch(&self, _: &ToolCall, _: &ToolCallContext<'_>) -> ToolOutcome {
                panic!("no command may start without a provable window");
            }
        }

        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let dyn_clock: Rc<dyn Clock> = clock.clone();
        let ran = aiperf_core::clock::drive_sim_body(clock.clone(), async move {
            run_external_command(
                Rc::new(PanicsOnDispatch),
                Some(10_000_000_000),
                &["x".to_owned()],
                &dyn_clock,
                &CancelLatch::new(),
            )
            .await
        });
        assert_eq!(ran.termination, ExternalTermination::WallTime);
        assert_eq!(
            ran.outcome.stop,
            AgentStopReason::Limit {
                limit: AgentLimitKind::WallTime
            }
        );
        assert!(ran.outcome.stop.needs_verification());
        assert_eq!(ran.outcome.ledger.wall_time_ns, 10_000_000_000);
        assert_eq!(ran.output_bytes, 0);
    }

    /// The wall latch remains the backstop that releases a dispatched call
    /// whose exec never settles on its own; the request it saw was capped
    /// the reserve before the wall.
    #[test]
    fn the_wall_latch_releases_a_wedged_dispatch() {
        struct WaitsForStop {
            seen: RefCell<Option<Option<u64>>>,
        }

        #[async_trait(?Send)]
        impl ToolDispatcher for WaitsForStop {
            fn supports(&self, _: &str) -> bool {
                true
            }

            async fn dispatch(&self, call: &ToolCall, cx: &ToolCallContext<'_>) -> ToolOutcome {
                *self.seen.borrow_mut() = Some(cx.timeout_ns);
                cx.stop.token().cancelled().await;
                ToolOutcome {
                    call_id: call.call_id.clone(),
                    termination: ToolTermination::Interrupted,
                    output: bytes::Bytes::new(),
                    raw_output_bytes: 0,
                    duration_ns: 0,
                }
            }
        }

        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let dyn_clock: Rc<dyn Clock> = clock.clone();
        let dispatcher = Rc::new(WaitsForStop {
            seen: RefCell::new(None),
        });
        let ran = aiperf_core::clock::drive_sim_body(clock.clone(), {
            let dispatcher = dispatcher.clone();
            async move {
                run_external_command(
                    dispatcher,
                    Some(16_000_000_000),
                    &["x".to_owned()],
                    &dyn_clock,
                    &CancelLatch::new(),
                )
                .await
            }
        });
        assert_eq!(ran.termination, ExternalTermination::WallTime);
        assert_eq!(
            dispatcher.seen.borrow_mut().take(),
            Some(Some(1_000_000_000)),
            "the request was capped the reserve before the 16 s wall"
        );
    }
}
