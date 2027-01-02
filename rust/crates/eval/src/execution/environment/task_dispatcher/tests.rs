// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{cell::Cell, collections::BTreeMap};

use crate::execution::task_runtime::{
    EvalTaskFactory, HelperTransport, LocalBoxFuture, OpenTaskBudget, OpenedTask, PreparedTaskOpen,
    TaskAdmissionRequest, TaskMechanism,
};
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperMode, OwnedTaskIdentity, TargetObservation, TaskCommandContext,
    TaskPathProtections, TaskRole,
};
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::environment::EnvLabel;
use aiperf_workloads::agent::api::environment::EnvironmentOpenContext;
use aiperf_workloads::agent::api::environment::EnvironmentReaper;

use super::*;

/// Effect-only fake. Every state transition and admission decision remains in
/// the actual factory/runtime; these tests never create a second state machine.
struct NoCommands {
    context: Option<TaskCommandContext>,
    attachments: Cell<usize>,
    deletions: Cell<usize>,
}

impl TaskMechanism for NoCommands {
    fn admit(&self, _: TaskAdmissionRequest<'_>) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        panic!("tests construct their immutable preparation directly")
    }

    /// This effect-only fake mounts nothing and has no helper executable: the
    /// explicit empty inventory, never a real provider's answer.
    fn path_protections(
        &self,
        _: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        Ok(TaskPathProtections::scripted_fake())
    }

    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            Ok(TargetObservation {
                identity: open.identity.clone(),
                is_ready: true,
                is_admitted: true,
                context: self.context.clone(),
                restart: None,
                recreate: None,
            })
        })
    }

    fn inspect<'a>(
        &'a self,
        identity: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            Ok(TargetObservation {
                identity: identity.clone(),
                is_ready: true,
                is_admitted: true,
                context: self.context.clone(),
                restart: None,
                recreate: None,
            })
        })
    }

    fn open_helper_stream<'a>(
        &'a self,
        _: &'a OwnedTaskIdentity,
        _: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.attachments.set(self.attachments.get() + 1);
        Box::pin(async { Err(TaskRuntimeError::Transport) })
    }

    fn delete<'a>(
        &'a self,
        _: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        self.deletions.set(self.deletions.get() + 1);
        Box::pin(async { Ok(DeletionObservation { is_absent: true }) })
    }
}

fn authored_context() -> TaskCommandContext {
    TaskCommandContext {
        cwd: "/task/workspace".to_owned(),
        environment: BTreeMap::from([
            ("HOME".to_owned(), "/home/authored".to_owned()),
            ("TASK_LITERAL".to_owned(), "preserved".to_owned()),
        ]),
        uid: 1701,
        gid: 1702,
        groups: vec![1703],
    }
}

async fn open_no_commands(
    context: Option<TaskCommandContext>,
) -> (OpenedTask, Rc<NoCommands>, Rc<dyn Clock>) {
    let mechanism = Rc::new(NoCommands {
        context,
        attachments: Cell::new(0),
        deletions: Cell::new(0),
    });
    let clock: Rc<dyn Clock> = crate::execution::environment::test_clock::FixtureClock::new();
    let opened = open_fixture(mechanism.clone(), clock.clone()).await;
    (opened, mechanism, clock)
}

async fn open_fixture(mechanism: Rc<dyn TaskMechanism>, clock: Rc<dyn Clock>) -> OpenedTask {
    try_open_fixture(mechanism, clock).await.unwrap()
}

async fn try_open_fixture(
    mechanism: Rc<dyn TaskMechanism>,
    clock: Rc<dyn Clock>,
) -> Result<OpenedTask, TaskRuntimeError> {
    let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
    let label = EnvLabel::new("task-dispatch-test").unwrap();
    let prepared = PreparedTaskOpen {
        source_install: None,
        topology: None,
        identity: OwnedTaskIdentity {
            task_id: "task-dispatch".into(),
            backend: "fixture".into(),
            site: "local-fixture".into(),
            resource: "task".into(),
            generation: "generation-1".into(),
            container_generation: None,
            container: "task".into(),
            image: "fixture@sha256:identity".into(),
        },
        role: TaskRole::Agent,
        inputs: Default::default(),
        provider: Rc::new(()),
    };
    let factory = EvalTaskFactory::new(mechanism.clone());
    factory
        .open_task(
            &prepared,
            EnvironmentOpenContext {
                reaper: &reaper,
                clock: &clock,
                label: &label,
                agent_deadline: None,
            },
            OpenTaskBudget::CurrentV1(Deadline::from_timeout(
                clock.clone(),
                Duration::from_secs(5),
            )),
        )
        .await
}

fn call(name: &str, args: &str) -> ToolCall {
    ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("fixture-call").unwrap(),
        name: name.to_owned(),
        args: Bytes::copy_from_slice(args.as_bytes()),
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_large_payload_is_installed_once_and_poll_reuses_the_original_command() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            mechanism.push_command(FakeCommand {
                stdout: b"done".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let mut opened = open_fixture(mechanism.clone(), clock.clone()).await;
            // Raw image defaults remain independent of the provider's complete
            // observed first-window selection retained by the opened runtime.
            mechanism.set_command_context_base(
                crate::execution::task_runtime::TaskContextRequest {
                    user: crate::execution::task_runtime::TaskUserResolution::Lookup("0".into()),
                    cwd: "/image".into(),
                    environment: BTreeMap::from([("IMAGE_ONLY".into(), "image".into())]),
                    home_policy:
                        crate::execution::task_runtime::TaskHomePolicy::ResolvedUserDefault,
                },
            );
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let payload = format!("#{}\nprintf done", "x".repeat(2 * 1024 * 1024));
            let command = call("bash", &serde_json::json!({"command": payload}).to_string());
            let stop = CancelLatch::new();
            let running = dispatcher
                .dispatch(
                    &command,
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1),
                    },
                )
                .await;
            assert!(matches!(
                running.termination,
                ToolTermination::Running { .. }
            ));
            assert_eq!(mechanism.commands().len(), 1);
            let request = &mechanism.commands()[0];
            assert_eq!(request.purpose, CommandPurpose::Agent);
            assert_eq!(request.uid, 1701);
            assert_eq!(request.gid, 1702);
            assert_eq!(request.groups, [1703]);
            assert_eq!(request.cwd, "/task/workspace");
            assert_eq!(request.environment["HOME"], "/home/authored");
            assert_eq!(request.environment["PAGER"], "cat");
            assert!(request.argv.iter().all(|arg| arg.len() < 4096));
            assert_eq!(mechanism.installs().len(), 1);
            assert_eq!(mechanism.installs()[0].1, payload.as_bytes());
            assert_eq!(mechanism.installs()[0].0.uid, 1701);
            assert_eq!(mechanism.installs()[0].0.gid, 1702);
            mechanism.release();
            let exited = dispatcher
                .dispatch(
                    &call("bash_poll", "{}"),
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_000_000_000),
                    },
                )
                .await;
            assert_eq!(exited.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(exited.output, "done");
            assert_eq!(mechanism.commands().len(), 1, "poll never replays Start");
            let next = dispatcher
                .dispatch(
                    &call("bash", r#"{"command":"printf next"}"#),
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_000_000_000),
                    },
                )
                .await;
            assert_eq!(next.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(
                mechanism.commands().len(),
                2,
                "completed command releases its slot"
            );
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            let boundary = opened.task.quiesce_agent(&limit).await.unwrap();
            let successor = opened
                .windows
                .advance(
                    boundary,
                    crate::execution::task_runtime::TaskWindowInputs {
                        user: Some("alice".into()),
                        cwd: Some("/second".into()),
                        environment: BTreeMap::from([("SECOND_ONLY".into(), "second".into())]),
                        ..Default::default()
                    },
                    &limit,
                )
                .await
                .unwrap();
            successor.activate_agent(None).unwrap();
            let successor_dispatcher = TaskToolDispatcher::new(successor, clock, 64);
            mechanism.push_command(FakeCommand {
                stdout: b"selected".to_vec(),
                ..Default::default()
            });
            let selected = successor_dispatcher
                .dispatch(
                    &call("bash", r#"{"command":"printf selected"}"#),
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_000_000_000),
                    },
                )
                .await;
            assert_eq!(selected.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(selected.output, "selected");
            let requests = mechanism.commands();
            assert_eq!(requests.len(), 3);
            assert_eq!((requests[2].uid, requests[2].gid), (1000, 1000));
            assert_eq!(requests[2].cwd, "/second");
            assert_eq!(requests[2].environment["HOME"], "/home/proofuser");
            assert_eq!(requests[2].environment["IMAGE_ONLY"], "image");
            assert_eq!(requests[2].environment["SECOND_ONLY"], "second");
            assert!(!requests[2].environment.contains_key("TASK_LITERAL"));
            let installs = mechanism.installs();
            assert_eq!(installs.len(), 3);
            assert_eq!((installs[2].0.uid, installs[2].0.gid), (1000, 1000));
            assert_eq!(installs[2].1, b"printf selected");
            assert_eq!(
                mechanism.stops(),
                0,
                "normal completion never kills released descendants"
            );
            assert_eq!(mechanism.creates(), 1);
            opened.guard.close().await.unwrap();
            assert_eq!(mechanism.deletes(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_command_is_refused_only_at_the_concurrent_command_limit() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use aiperf_core::model::agent::spec::MAX_PARALLEL_TOOL_CALLS;
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            let clock: Rc<dyn Clock> = crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            // Independent concurrent commands are admitted below the pool
            // capacity: each stages its own payload and launches its own
            // command.
            for seq in 0..MAX_PARALLEL_TOOL_CALLS {
                mechanism.push_command(FakeCommand {
                    stdout: format!("held-{seq}").into_bytes(),
                    is_held: true,
                    ..Default::default()
                });
                let running = dispatcher
                    .dispatch(
                        &call(
                            "bash",
                            &serde_json::json!({"command": format!("sleep 10{seq}")}).to_string(),
                        ),
                        &ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
                            planned_seq: Some(seq as u64),
                            stop: &stop,
                            timeout_ns: Some(1),
                        },
                    )
                    .await;
                assert!(
                    matches!(running.termination, ToolTermination::Running { .. }),
                    "command {seq} below capacity is admitted"
                );
            }
            assert_eq!(mechanism.commands().len(), MAX_PARALLEL_TOOL_CALLS);
            assert_eq!(mechanism.installs().len(), MAX_PARALLEL_TOOL_CALLS);
            // Only at the limit is the next command refused, launching and
            // staging nothing.
            let denied = dispatcher
                .dispatch(
                    &call("bash", r#"{"command":"not launched"}"#),
                    &ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
                        planned_seq: Some(99),
                        stop: &stop,
                        timeout_ns: Some(1),
                    },
                )
                .await;
            assert!(matches!(
                denied.termination,
                ToolTermination::Denied {
                    reason: DenyReason::CommandActive
                }
            ));
            assert_eq!(
                denied.output.as_ref(),
                b"The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first."
            );
            assert_eq!(
                mechanism.commands().len(),
                MAX_PARALLEL_TOOL_CALLS,
                "the refusal launched nothing"
            );
            assert_eq!(
                mechanism.installs().len(),
                MAX_PARALLEL_TOOL_CALLS,
                "the refusal staged nothing"
            );
            // While all of them are still running, one poll observes every
            // command and labels each block by its command generation.
            let running = dispatcher
                .dispatch(
                    &call("bash_poll", "{}"),
                    &ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1),
                    },
                )
                .await;
            assert!(
                matches!(running.termination, ToolTermination::Running { .. }),
                "any running command keeps the aggregate Running"
            );
            assert_eq!(
                String::from_utf8_lossy(&running.output)
                    .matches("[command ")
                    .count(),
                MAX_PARALLEL_TOOL_CALLS,
                "each running command is labelled by its generation"
            );
            // Once released, all of them exit and the aggregate reports their
            // shared exit 0.
            for _ in 0..MAX_PARALLEL_TOOL_CALLS {
                mechanism.release();
            }
            let exited = dispatcher
                .dispatch(
                    &call("bash_poll", "{}"),
                    &ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(1_000_000_000),
                    },
                )
                .await;
            assert_eq!(exited.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(
                mechanism.commands().len(),
                MAX_PARALLEL_TOOL_CALLS,
                "poll never replays Start"
            );
            assert!(!opened.task.has_live_command());
            let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            opened.task.quiesce_agent(&limit).await.unwrap();
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn an_authored_duration_sets_the_task_route_window() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    // Harbor bf991e49 terminus_2.py:1310 resolves a command's wait as
    // `min(parsed_cmd.duration, 60)`: the model authors it, an absent value is
    // the parser default of one second, and the session limit bounds both. The
    // sandbox route resolves the same policy; this pins the task route's own
    // use of it, which the shared helper's unit tests cannot.
    //
    // The windows here are deliberately sub-second. This case proves PLUMBING —
    // that the resolved value reaches the runtime as the observation's
    // `after_ns` — and the helper's own unit tests prove the ARITHMETIC,
    // including the 60 s clamp, without spending wall time to do it. Authoring
    // a 30 s or 60 s window here would make this a ~90 s test that re-proves a
    // pure function.
    for (args, session, expected) in [
        (
            r#"{"command":"sleep 600","duration":0.05}"#,
            600_000_000_000u64,
            50_000_000u64,
        ),
        (
            r#"{"command":"sleep 600","duration":0.03}"#,
            20_000_000,
            20_000_000,
        ),
        (r#"{"command":"sleep 600"}"#, 600_000_000_000, 1_000_000_000),
        (r#"{"command":"sleep 600"}"#, 50_000_000, 50_000_000),
        (
            r#"{"command":"sleep 600","duration":0}"#,
            600_000_000_000,
            0,
        ),
    ] {
        tokio::task::LocalSet::new()
            .run_until(async {
                let mechanism = Rc::new(FakeMechanism::new());
                mechanism.set_context(authored_context());
                mechanism.push_command(FakeCommand {
                    stdout: b"partial".to_vec(),
                    is_held: true,
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> =
                    crate::execution::environment::test_clock::FixtureClock::new();
                let opened = open_fixture(mechanism.clone(), clock.clone()).await;
                opened.task.activate_agent(None).unwrap();
                let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
                let stop = CancelLatch::new();
                let outcome = dispatcher
                    .dispatch(
                        &call("bash", args),
                        &ToolCallContext {
                            max_parallel_tool_calls:
                                aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                            planned_seq: None,
                            stop: &stop,
                            timeout_ns: Some(session),
                        },
                    )
                    .await;
                assert_eq!(
                    outcome.termination,
                    ToolTermination::Running { after_ns: expected },
                    "{args} under a session limit of {session} ns"
                );
                let limit = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
                opened.task.quiesce_agent(&limit).await.unwrap();
                opened.guard.close().await.unwrap();
            })
            .await;
    }
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn dropped_observation_keeps_runtime_custody_until_quiescence() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new().run_until(async {
        let mechanism = Rc::new(FakeMechanism::new());
        mechanism.push_command(FakeCommand { is_held: true, ..Default::default() });
        let clock: Rc<dyn Clock> = crate::execution::environment::test_clock::FixtureClock::new();
        let opened = open_fixture(mechanism.clone(), clock.clone()).await;
        opened.task.activate_agent(None).unwrap();
        let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
        let stop = CancelLatch::new();
        let call = call("bash", r#"{"command":"sleep 100"}"#);
        let cx = ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,  planned_seq: None, stop: &stop, timeout_ns: None };
        let mut pending = Box::pin(dispatcher.dispatch(&call, &cx));
        tokio::select! {
            result = &mut pending => panic!("held command unexpectedly returned: {result:?}"),
            _ = async { while mechanism.commands().is_empty() { tokio::task::yield_now().await; } } => {},
        }
        drop(pending);
        assert!(opened.task.has_live_command());
        assert_eq!(mechanism.stops(), 0, "dropping observation is not a command kill");
        let evidence = opened.task.quiesce_agent(&Deadline::from_timeout(clock, Duration::from_secs(1))).await.unwrap();
        assert_eq!(evidence.identity(), &opened.task.identity());
        assert_eq!(mechanism.commands().len(), 1);
        assert_eq!(mechanism.stops(), 1);
        opened.guard.close().await.unwrap();
    }).await;
}

#[tokio::test]
async fn the_poll_aggregate_prefers_the_most_terminal_disposition() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, _, clock) = open_no_commands(Some(authored_context())).await;
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock, 8);
            let poll = call("bash_poll", "{}");
            let aggregate = |terms: Vec<ToolTermination>| {
                let observed = terms
                    .into_iter()
                    .map(|termination| dispatcher.outcome(&poll, termination, Bytes::new(), 0, 0))
                    .collect();
                dispatcher
                    .polled(&poll, observed, Duration::from_nanos(1), 0)
                    .termination
            };
            let running = ToolTermination::Running { after_ns: 1 };
            let timed_out = ToolTermination::TimedOut { after_ns: 1 };
            let failed = ToolTermination::Exited { code: 7 };
            // A lost sandbox outranks everything: it is a session terminal the
            // runner acts on, and folding it into an exit code would hide it.
            assert_eq!(
                aggregate(vec![running, ToolTermination::SandboxLost]),
                ToolTermination::SandboxLost
            );
            assert_eq!(aggregate(vec![timed_out, running]), running);
            assert_eq!(
                aggregate(vec![ToolTermination::Interrupted, timed_out]),
                timed_out
            );
            assert_eq!(
                aggregate(vec![failed, ToolTermination::Interrupted]),
                ToolTermination::Interrupted
            );
            // Zero means every observed command exited zero, never that one
            // particular command did.
            assert_eq!(
                aggregate(vec![ToolTermination::Exited { code: 0 }; 2]),
                ToolTermination::Exited { code: 0 }
            );
            assert_eq!(
                aggregate(vec![failed, ToolTermination::Exited { code: 0 }]),
                failed
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_settled_result_is_delivered_once_and_a_repeat_poll_reports_nothing() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            mechanism.push_command(FakeCommand {
                stdout: b"done".to_vec(),
                ..Default::default()
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            // The bash call settles inside its window, so the model has seen the
            // terminal result already.
            let ran = dispatcher
                .dispatch(&call("bash", r#"{"command":"echo done"}"#), &cx)
                .await;
            assert_eq!(ran.termination, ToolTermination::Exited { code: 0 });
            // A poll has nothing left to report: delivering it twice would
            // re-present a settled result as current.
            let polled = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            assert_eq!(
                polled.output,
                Bytes::from_static(b"There is no running command to poll.")
            );
            assert_eq!(polled.termination, ToolTermination::Exited { code: 2 });
            // And it stays that way: the record is retained but delivered.
            let again = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            assert_eq!(again.termination, ToolTermination::Exited { code: 2 });
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_command_that_outlives_its_window_is_polled_once_then_reports_nothing() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            mechanism.push_command(FakeCommand {
                stdout: b"partial".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1),
            };
            // The observation window closes while the command is still running,
            // so its result is NOT yet delivered.
            let running = dispatcher
                .dispatch(&call("bash", r#"{"command":"sleep 100"}"#), &cx)
                .await;
            assert!(matches!(
                running.termination,
                ToolTermination::Running { .. }
            ));
            // A poll while it is still live reports it again, unwindowed.
            let polled = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            assert!(matches!(
                polled.termination,
                ToolTermination::Running { .. }
            ));
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test]
async fn the_head_summary_repeats_each_disposition_and_the_pending_line_follows_the_label() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, _, clock) = open_no_commands(Some(authored_context())).await;
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock, 8);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            let poll = call("bash_poll", "{}");
            let exited = |code| CommandObservation {
                stdout: Vec::new(),
                stderr: Vec::new(),
                raw_output_bytes: 0,
                is_truncated: false,
                state: CommandState::Exited { exit_code: code },
            };
            // Two blocks: each carries its own label, and the summary repeats
            // both at the head where renderer truncation cannot drop them.
            let observed = vec![
                dispatcher.observed(
                    &poll,
                    exited(0),
                    "cmd-a",
                    ObservationContext {
                        label: 1,
                        labelled: true,
                        has_started: true,
                        wait: Duration::from_secs(1),
                    },
                    &cx,
                    0,
                ),
                dispatcher.observed(
                    &poll,
                    exited(7),
                    "cmd-b",
                    ObservationContext {
                        label: 2,
                        labelled: true,
                        has_started: true,
                        wait: Duration::from_secs(1),
                    },
                    &cx,
                    0,
                ),
            ];
            let out = dispatcher.polled(&poll, observed, Duration::from_secs(1), 0);
            assert_eq!(
                out.output.as_ref(),
                b"[commands] 1: exit 0 2: exit 7\n[command 1] exit 0\n[command 2] exit 7\n"
            );

            // A command whose start is not yet confirmed says so AFTER its
            // label, so the summary can still read the number and status.
            let unstarted = dispatcher.observed(
                &poll,
                CommandObservation {
                    stdout: Vec::new(),
                    stderr: Vec::new(),
                    raw_output_bytes: 0,
                    is_truncated: false,
                    state: CommandState::Running,
                },
                "cmd-c",
                ObservationContext {
                    label: 3,
                    labelled: true,
                    has_started: false,
                    wait: Duration::from_secs(1),
                },
                &cx,
                0,
            );
            let text = String::from_utf8_lossy(&unstarted.output);
            assert!(
                text.starts_with("[command 3] running\n"),
                "the label must come first so the summary can read it: {text}"
            );
            assert!(
                text.contains("[pending]"),
                "the unconfirmed start must be stated: {text}"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test]
async fn a_labelled_error_outcome_keeps_its_label_and_the_serial_default_does_not() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, _, clock) = open_no_commands(Some(authored_context())).await;
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock, 8);
            let call = call("bash", r#"{"command":"true"}"#);
            // An outcome that never went through `observed` — an interruption, a
            // failure, a lost sandbox — is still one block of a multi-block
            // batch, so it needs the same label its siblings carry or the head
            // summary reads its raw text in place of a number.
            let interrupted =
                dispatcher.deliver("cmd-a", 3, true, dispatcher.interrupted(&call, 0));
            assert_eq!(interrupted.termination, ToolTermination::Interrupted);
            assert_eq!(interrupted.output.as_ref(), b"[command 3] interrupted\n");

            let failed =
                dispatcher.deliver("cmd-b", 4, true, dispatcher.failed(&call, "helper died", 0));
            assert_eq!(failed.termination, ToolTermination::Exited { code: 125 });
            assert_eq!(failed.output.as_ref(), b"[command 4] exit 125\nhelper died");

            let lost =
                dispatcher.deliver("cmd-c", 5, true, dispatcher.lost(&call, "sandbox gone", 0));
            assert_eq!(lost.termination, ToolTermination::SandboxLost);
            assert_eq!(
                lost.output.as_ref(),
                b"[command 5] sandbox lost\nsandbox gone"
            );

            // At the serial default there is one block per call, so there is
            // nothing to correlate and the bytes stay exactly as they were.
            let unlabelled =
                dispatcher.deliver("cmd-d", 0, false, dispatcher.interrupted(&call, 0));
            assert!(unlabelled.output.is_empty());
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_harness_command_never_appears_in_a_poll() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            mechanism.push_command(FakeCommand {
                stdout: b"HARNESS-PROBE-OUTPUT".to_vec(),
                ..Default::default()
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            // A Harness probe shares the pool but is not the model's to see.
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            let harness = opened
                .task
                .command(CommandPurpose::Harness, vec!["probe".into()])
                .unwrap();
            let mut session = opened.task.start(harness, &deadline).await.unwrap();
            let _ = session.observe(Duration::from_secs(1)).await;
            opened.task.activate_agent(None).unwrap();
            let polled = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            let text = String::from_utf8_lossy(&polled.output);
            assert!(
                !text.contains("HARNESS-PROBE-OUTPUT"),
                "a Harness probe must never surface as a tool observation: {text}"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_label_counts_agent_commands_only() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            for _ in 0..2 {
                mechanism.push_command(FakeCommand {
                    stdout: b"ok".to_vec(),
                    ..Default::default()
                });
            }
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            // Two Harness probes run first, keeping the pool within its ceiling
            // alongside the two agent commands below. They must not consume a
            // label, or the number the model sees would depend on how many
            // healthcheck retries the timing happened to need.
            for _ in 0..2 {
                let harness = opened
                    .task
                    .command(CommandPurpose::Harness, vec!["probe".into()])
                    .unwrap();
                let mut session = opened.task.start(harness, &deadline).await.unwrap();
                let _ = session.observe(Duration::from_secs(1)).await;
            }
            opened.task.activate_agent(None).unwrap();
            for _ in 0..2 {
                let agent = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["work".into()])
                    .unwrap();
                let mut session = opened.task.start(agent, &deadline).await.unwrap();
                let _ = session.observe(Duration::from_secs(1)).await;
            }
            let labels: Vec<u64> = opened
                .task
                .active_sessions()
                .iter()
                .map(|session| session.label())
                .filter(|label| *label != 0)
                .collect();
            assert_eq!(
                labels,
                [1, 2],
                "agent commands are numbered from one regardless of harness probes"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test]
async fn a_two_block_poll_at_the_serial_default_labels_both_blocks() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, _, clock) = open_no_commands(Some(authored_context())).await;
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock, 8);
            let stop = CancelLatch::new();
            // The serial default. Labelling is decided by whether the poll can
            // return more than one block, not by the policy, so both blocks
            // carry a number and the head summary can read them.
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            let poll = call("bash_poll", "{}");
            let exited = |code| CommandObservation {
                stdout: Vec::new(),
                stderr: Vec::new(),
                raw_output_bytes: 0,
                is_truncated: false,
                state: CommandState::Exited { exit_code: code },
            };
            let observed = vec![
                dispatcher.observed(
                    &poll,
                    exited(0),
                    "cmd-a",
                    ObservationContext {
                        label: 1,
                        labelled: true,
                        has_started: true,
                        wait: Duration::from_secs(1),
                    },
                    &cx,
                    0,
                ),
                dispatcher.observed(
                    &poll,
                    exited(3),
                    "cmd-b",
                    ObservationContext {
                        label: 2,
                        labelled: true,
                        has_started: true,
                        wait: Duration::from_secs(1),
                    },
                    &cx,
                    0,
                ),
            ];
            let out = dispatcher.polled(&poll, observed, Duration::from_secs(1), 0);
            assert_eq!(
                out.output.as_ref(),
                b"[commands] 1: exit 0 2: exit 3\n[command 1] exit 0\n[command 2] exit 3\n"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn evicting_an_owed_agent_result_is_counted_but_a_probe_eviction_is_not() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            for _ in 0..10 {
                mechanism.push_command(FakeCommand {
                    stdout: b"ok".to_vec(),
                    ..Default::default()
                });
            }
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            let run = |purpose| {
                let task = opened.task.clone();
                let deadline = deadline.clone();
                async move {
                    let command = task.command(purpose, vec!["work".into()]).unwrap();
                    let mut session = task.start(command, &deadline).await.unwrap();
                    let _ = session.observe(Duration::from_secs(1)).await;
                }
            };
            // A Harness probe is never delivered, so evicting one must NOT be
            // reported: the model never owned its result. Five probes against a
            // ceiling of four means one eviction, and it must be free.
            for _ in 0..5 {
                run(CommandPurpose::Harness).await;
            }
            assert_eq!(
                opened.task.take_dropped_owed(),
                0,
                "a probe eviction is not a loss the model suffered"
            );
            opened.task.activate_agent(None).unwrap();
            // Four agent commands fill the pool and none is polled, so all four
            // results are still owed. The settled probes are evicted first, for
            // free, and none of those evictions is a loss either.
            for _ in 0..4 {
                run(CommandPurpose::Agent).await;
            }
            assert_eq!(
                opened.task.take_dropped_owed(),
                0,
                "evicting a settled probe is still free"
            );
            // Every settled record is now an owed agent result, so the fifth
            // evicts the oldest of them. That IS a loss.
            run(CommandPurpose::Agent).await;
            assert_eq!(
                opened.task.take_dropped_owed(),
                1,
                "an owed agent result was evicted and must be counted"
            );
            // Taking it resets it, so it is never reported twice.
            assert_eq!(opened.task.take_dropped_owed(), 0);
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_dropped_result_is_stated_in_the_poll_the_model_makes_next() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            for _ in 0..10 {
                mechanism.push_command(FakeCommand {
                    stdout: b"ok".to_vec(),
                    ..Default::default()
                });
            }
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
            opened.task.activate_agent(None).unwrap();
            // Five owed agent results into a pool of four: the fifth evicts the
            // oldest, which is a loss the model has not been told about yet.
            for _ in 0..5 {
                let command = opened
                    .task
                    .command(CommandPurpose::Agent, vec!["work".into()])
                    .unwrap();
                let mut session = opened.task.start(command, &deadline).await.unwrap();
                let _ = session.observe(Duration::from_secs(1)).await;
            }
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 8);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            let out = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            let text = String::from_utf8_lossy(&out.output);
            assert!(
                text.contains(
                    "[dropped] 1 settled command result(s) were discarded before you observed them"
                ),
                "a loss the model suffered must be stated, not silent: {text}"
            );
            // Stated once. The count was taken, so the next poll is clean.
            let again = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            let again = String::from_utf8_lossy(&again.output);
            assert!(
                !again.contains("[dropped]"),
                "the loss must not be reported twice: {again}"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn the_serial_default_refuses_a_second_command_while_one_is_live() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            mechanism.push_command(FakeCommand { is_held: true, ..Default::default() });
            let clock: Rc<dyn Clock> = crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            // The serial default: one, not the ceiling. This is the
            // reference-comparable configuration, and the refusal it produces
            // must be the one the reference harness produces.
            let cx = ToolCallContext {
                max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: None,
            };
            let held_call = call("bash", r#"{"command":"sleep 100"}"#);
            let mut held = Box::pin(dispatcher.dispatch(&held_call, &cx));
            tokio::select! {
                result = &mut held => panic!("held command unexpectedly returned: {result:?}"),
                _ = async {
                    while mechanism.commands().is_empty() { tokio::task::yield_now().await; }
                } => {},
            }
            drop(held);
            assert!(opened.task.has_live_command());
            let denied = dispatcher
                .dispatch(&call("bash", r#"{"command":"not launched"}"#), &cx)
                .await;
            assert!(
                matches!(
                    denied.termination,
                    ToolTermination::Denied { reason: DenyReason::CommandActive }
                ),
                "the serial default refuses rather than admitting: {:?}",
                denied.termination
            );
            assert_eq!(
                denied.output,
                Bytes::from_static(b"The concurrent command limit is reached; the requested command was NOT launched. Use bash_poll to observe the running commands first.")
            );
            assert_eq!(mechanism.installs().len(), 1, "the refused call staged nothing");
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn canceled_start_cannot_be_overtaken_or_replayed() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            for quiesce_before_start in [false, true] {
                let mechanism = Rc::new(FakeMechanism::new());
                mechanism.push_command(FakeCommand {
                    is_held: true,
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = crate::execution::environment::test_clock::FixtureClock::new();
                let opened = open_fixture(mechanism.clone(), clock.clone()).await;
                opened.task.activate_agent(None).unwrap();
                mechanism.hold_attach(true);
                let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
                let stop = CancelLatch::new();
                let call = call("bash", r#"{"command":"sleep 100"}"#);
                let cx = ToolCallContext { max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::MAX,  planned_seq: None, stop: &stop,
                timeout_ns: Some(1), };
                let mut pending = Box::pin(dispatcher.dispatch(&call, &cx));
                tokio::select! {
                    result = &mut pending => panic!("held attachment unexpectedly returned: {result:?}"),
                    _ = async {
                        while !opened.task.has_live_command() {
                            tokio::task::yield_now().await;
                        }
                    } => {},
                }
                drop(pending);
                assert!(opened.task.has_live_command());
                // Below the concurrent-command limit a second dispatch is
                // ADMITTED, not denied: it registers its own slot and parks on
                // the held attach, never overtaking or replaying the canceled
                // start.
                let mut admitted = Box::pin(dispatcher.dispatch(&call, &cx));
                tokio::select! {
                    result = &mut admitted => panic!("a second dispatch below the limit is admitted, not denied: {:?}", result.termination),
                    _ = async {
                        while opened.task.active_sessions().len() < 2 {
                            tokio::task::yield_now().await;
                        }
                    } => {},
                }
                drop(admitted);
                assert!(mechanism.commands().is_empty());
                assert!(mechanism.installs().is_empty());
                // Settle the admitted slot's not-yet-attached driver so the
                // release below leaves only the canceled start to drive; a
                // pre-Start settlement sends no Stop frame.
                let mut admitted = opened.task.active_sessions().into_iter().nth(1).unwrap();
                let mut settling = Box::pin(admitted.settle(Duration::from_secs(60)));
                tokio::select! {
                    biased;
                    _ = &mut settling => {},
                    _ = std::future::ready(()) => {},
                }
                drop(settling);
                // One notify per parked attach: both drivers were held.
                mechanism.hold_attach(false);
                mechanism.hold_attach(false);
                let cleanup = Deadline::from_timeout(clock.clone(), Duration::from_secs(1));
                if quiesce_before_start {
                    // Poll settlement before releasing the staged transfer's
                    // driver: quiescence must suppress the not-yet-issued Start.
                    opened.task.quiesce_agent(&cleanup).await.unwrap();
                    assert!(mechanism.commands().is_empty());
                    assert_eq!(mechanism.stops(), 0);
                } else {
                    aiperf_core::clock::timeout(&clock, 1_000_000_000, async {
                        while mechanism.commands().is_empty() {
                            tokio::task::yield_now().await;
                        }
                    })
                    .await
                    .expect("the runtime retains the abandoned start");
                    assert_eq!(mechanism.stops(), 0, "observer cancellation is not Stop");
                    opened.task.quiesce_agent(&cleanup).await.unwrap();
                    assert_eq!(mechanism.commands().len(), 1);
                    assert_eq!(mechanism.stops(), 1);
                }
                assert_eq!(
                    mechanism.installs().len(),
                    2,
                    "each admitted dispatch staged its own payload exactly once"
                );
                assert!(!opened.task.has_live_command());
                opened.guard.close().await.unwrap();
            }
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn external_commands_use_the_same_task_dispatcher_and_keep_authored_exit_137() {
    use crate::execution::environment::external_command::run_external_command;
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use crate::model::wire::external_agent::ExternalTermination;
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.push_command(FakeCommand {
                stdout: b"provider transcript".to_vec(),
                exit_code: 137,
                ..Default::default()
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = Rc::new(TaskToolDispatcher::new(
                opened.task.clone(),
                clock.clone(),
                1,
            ));
            let outcome = run_external_command(
                dispatcher,
                Some(30_000_000_000),
                &["provider".to_owned(), "literal argument".to_owned()],
                &clock,
                &CancelLatch::new(),
            )
            .await;
            assert_eq!(
                outcome.termination,
                ExternalTermination::Exited { code: 137 }
            );
            assert_eq!(
                outcome.output, "provider transcript",
                "no native observation truncation in terminal capture"
            );
            assert_eq!(
                mechanism.installs()[0].1,
                b"exec 'provider' 'literal argument'"
            );
            assert_eq!(mechanism.commands()[0].purpose, CommandPurpose::Agent);
            assert_eq!(mechanism.stops(), 0);
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[test]
fn external_untimed_finish_live_cancel_and_explicit_deadline_use_real_task_sessions() {
    use crate::execution::environment::external_command::run_external_command;
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use crate::model::wire::external_agent::ExternalTermination;
    use aiperf_core::clock::SimClock;

    // The held command crosses many observation windows. Neither absence nor
    // cancellation is represented by a large finite lifetime.
    for mode in ["finish", "cancel", "deadline"] {
        let sim = Rc::new(SimClock::new());
        let clock: Rc<dyn Clock> = sim.clone();
        aiperf_core::clock::drive_sim_body(sim, async move {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.push_command(FakeCommand {
                stdout: b"agent output".to_vec(),
                is_held: true,
                ..Default::default()
            });
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = Rc::new(TaskToolDispatcher::new(
                opened.task.clone(),
                clock.clone(),
                64,
            ));
            let abort = CancelLatch::new();
            let argv = ["provider".to_owned()];
            let execution = run_external_command(
                dispatcher,
                (mode == "deadline").then_some(40_000_000_000),
                &argv,
                &clock,
                &abort,
            );
            let control = async {
                clock.clone().sleep(80_000_000_000).await;
                assert_eq!(
                    mechanism.commands().len(),
                    1,
                    "the real command must have started"
                );
                if mode == "cancel" {
                    assert_eq!(
                        mechanism.stops(),
                        0,
                        "no wall deadline stopped the live command"
                    );
                    abort.fire(CancelSource::Operator);
                } else if mode == "finish" {
                    assert_eq!(
                        mechanism.stops(),
                        0,
                        "untimed command survives observation windows"
                    );
                    mechanism.release();
                }
            };
            let (ran, ()) = tokio::join!(execution, control);
            match mode {
                "finish" => {
                    assert_eq!(ran.termination, ExternalTermination::Exited { code: 0 });
                    assert_eq!(
                        ran.outcome.stop,
                        aiperf_core::model::agent::stop::AgentStopReason::Submitted
                    );
                    assert_eq!(ran.outcome.ledger.wall_time_ns, 80_000_000_000);
                }
                "cancel" => {
                    assert_eq!(
                        ran.termination,
                        ExternalTermination::Cancelled {
                            source: CancelSource::Operator
                        }
                    );
                    assert!(!ran.outcome.stop.needs_verification());
                }
                _ => {
                    assert_eq!(ran.termination, ExternalTermination::WallTime);
                    assert!(ran.outcome.stop.needs_verification());
                    assert!(ran.outcome.ledger.wall_time_ns < 40_000_000_000);
                }
            }
            opened
                .task
                .quiesce_agent(&Deadline::from_timeout(clock, Duration::from_secs(5)))
                .await
                .unwrap();
            assert_eq!(mechanism.stops(), usize::from(mode != "finish"));
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
        });
    }
}

#[test]
fn terminal_deadline_is_proven_settlement_not_an_authored_exit() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use aiperf_core::clock::ClockDeadline;
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    aiperf_core::clock::drive_sim_body(sim, async move {
        let mechanism = Rc::new(FakeMechanism::new());
        mechanism.push_command(FakeCommand {
            is_held: true,
            ..Default::default()
        });
        let opened = open_fixture(mechanism.clone(), clock.clone()).await;
        opened
            .task
            .activate_agent(Some(ClockDeadline::start(clock.clone(), 50_000_000)))
            .unwrap();
        let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
        let stop = CancelLatch::new();
        let outcome = dispatcher
            .dispatch(
                &call(TERMINAL_BASH_TOOL, r#"{"command":"sleep 100"}"#),
                &ToolCallContext {
                    max_parallel_tool_calls:
                        aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                    planned_seq: None,
                    stop: &stop,
                    timeout_ns: Some(500_000_000),
                },
            )
            .await;
        assert!(matches!(
            outcome.termination,
            ToolTermination::TimedOut { .. }
        ));
        assert_eq!(mechanism.stops(), 1);
        opened
            .task
            .quiesce_agent(&Deadline::from_timeout(clock, Duration::from_secs(1)))
            .await
            .unwrap();
        opened.guard.close().await.unwrap();
    });
}

#[test]
fn positive_short_terminal_allowances_dispatch_without_a_fixed_minimum() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use aiperf_core::clock::ClockDeadline;
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    aiperf_core::clock::drive_sim_body(sim, async move {
        for allowance in [
            1_000_000,
            999_999_999,
            1_000_000_000,
            15_000_000_000,
            15_999_999_999,
            16_000_000_000,
            16_000_000_001,
        ] {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.push_command(FakeCommand {
                stdout: b"done".to_vec(),
                ..Default::default()
            });
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened
                .task
                .activate_agent(Some(ClockDeadline::start(clock.clone(), allowance)))
                .unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            let outcome = dispatcher
                .dispatch(
                    &call(TERMINAL_BASH_TOOL, r#"{"command":"true"}"#),
                    &ToolCallContext {
                        max_parallel_tool_calls:
                            aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                        planned_seq: None,
                        stop: &stop,
                        timeout_ns: Some(allowance),
                    },
                )
                .await;
            assert_eq!(
                outcome.termination,
                ToolTermination::Exited { code: 0 },
                "{allowance}"
            );
            assert_eq!(outcome.output, "done");
            assert_eq!(
                mechanism.commands().len(),
                1,
                "{allowance}: command never started"
            );
            assert_eq!(mechanism.commands()[0].purpose, CommandPurpose::Agent);
            let original = opened
                .task
                .quiesce_agent(&Deadline::from_timeout(
                    clock.clone(),
                    Duration::from_secs(1),
                ))
                .await
                .unwrap();
            assert_eq!(original.identity(), &opened.task.identity());
            opened.guard.close().await.unwrap();
        }
    });
}

#[test]
fn untimed_terminal_launch_needs_no_deadline() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    let sim = Rc::new(aiperf_core::clock::SimClock::new());
    let clock: Rc<dyn Clock> = sim.clone();
    aiperf_core::clock::drive_sim_body(sim, async move {
        let mechanism = Rc::new(FakeMechanism::new());
        mechanism.push_command(FakeCommand {
            stdout: b"done".to_vec(),
            ..Default::default()
        });
        let opened = open_fixture(mechanism.clone(), clock.clone()).await;
        opened.task.activate_agent(None).unwrap();
        let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
        let stop = CancelLatch::new();
        let outcome = dispatcher
            .dispatch(
                &call(TERMINAL_BASH_TOOL, r#"{"command":"true"}"#),
                &ToolCallContext {
                    max_parallel_tool_calls:
                        aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                    planned_seq: None,
                    stop: &stop,
                    timeout_ns: None,
                },
            )
            .await;
        // No authored or operator deadline: the terminal launch is admitted
        // with no lifetime and the command's own exit proves settlement.
        assert_eq!(outcome.termination, ToolTermination::Exited { code: 0 });
        assert_eq!(outcome.output, "done");
        opened.guard.close().await.unwrap();
    });
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn phase_admission_and_quiescence_are_owned_by_the_real_runtime() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, mechanism, clock) = open_no_commands(Some(authored_context())).await;
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 64);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1),
            };
            let command = call("bash", r#"{"command":"printf authored"}"#);
            let refused = dispatcher.dispatch(&command, &cx).await;
            assert_eq!(refused.termination, ToolTermination::SandboxLost);
            assert_eq!(
                mechanism.attachments.get(),
                0,
                "no effect before activation"
            );
            opened.task.activate_agent(None).unwrap();
            assert_eq!(opened.task.command_context().unwrap(), &authored_context());
            let evidence = opened
                .task
                .quiesce_agent(&Deadline::from_timeout(clock, Duration::from_secs(1)))
                .await
                .unwrap();
            assert_eq!(evidence.identity(), &opened.task.identity());
            let refused = dispatcher.dispatch(&command, &cx).await;
            assert_eq!(refused.termination, ToolTermination::SandboxLost);
            assert_eq!(
                mechanism.attachments.get(),
                0,
                "quiescence permanently closes Agent admission"
            );
            opened.guard.close().await.unwrap();
            assert_eq!(mechanism.deletions.get(), 1);
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn stopped_and_malformed_calls_do_not_start_or_replay_commands() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, mechanism, clock) = open_no_commands(Some(authored_context())).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock, 64);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1),
            };
            let no_command = dispatcher.dispatch(&call("bash_poll", "{}"), &cx).await;
            assert_eq!(no_command.termination, ToolTermination::Exited { code: 2 });
            let malformed = dispatcher
                .dispatch(&call("bash_poll", r#"{"command":"sensitive-canary"}"#), &cx)
                .await;
            assert_eq!(malformed.termination, ToolTermination::SandboxLost);
            assert!(!String::from_utf8_lossy(&malformed.output).contains("sensitive-canary"));
            stop.fire(CancelSource::WallTime);
            let stopped = dispatcher
                .dispatch(&call("bash", r#"{"command":"printf never"}"#), &cx)
                .await;
            assert_eq!(stopped.termination, ToolTermination::Interrupted);
            assert_eq!(mechanism.attachments.get(), 0);
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn output_projection_preserves_authored_exits_failure_tails_and_raw_counts() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let (opened, _, clock) = open_no_commands(Some(authored_context())).await;
            let started = clock.now_ns();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock, 8);
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                // The terminal launcher's effective wait is its authored
                // timeout, which is what the deadline case below reports.
                timeout_ns: Some(2_000_000_000),
            };
            for exit_code in [0, 124, 137] {
                let observation = CommandObservation {
                    stdout: b"head-middle-".to_vec(),
                    stderr: b"tail".to_vec(),
                    raw_output_bytes: 100_000,
                    is_truncated: true,
                    state: CommandState::Exited { exit_code },
                };
                // A native tool takes the bounded semantic view.
                let bounded = dispatcher.observed(
                    &call("bash", "{}"),
                    observation.clone(),
                    "projection-command",
                    ObservationContext {
                        label: 1,
                        labelled: false,
                        has_started: true,
                        wait: Duration::from_secs(1),
                    },
                    &cx,
                    started,
                );
                assert_eq!(
                    bounded.termination,
                    ToolTermination::Exited { code: exit_code }
                );
                assert_eq!(bounded.output, "headtail");
                assert_eq!(bounded.raw_output_bytes, 100_000);
                // The internal terminal launcher takes the diagnostic view,
                // which has no second observation cap.
                let terminal = dispatcher.observed(
                    &call(TERMINAL_BASH_TOOL, "{}"),
                    observation,
                    "projection-command",
                    ObservationContext {
                        label: 1,
                        labelled: false,
                        has_started: true,
                        wait: Duration::from_secs(1),
                    },
                    &cx,
                    started,
                );
                assert_eq!(
                    terminal.output, "head-middle-tail",
                    "terminal capture has no second observation cap"
                );
            }
            let timed = dispatcher.observed(
                &call(TERMINAL_BASH_TOOL, "{}"),
                CommandObservation {
                    stdout: vec![],
                    stderr: vec![],
                    raw_output_bytes: 0,
                    is_truncated: false,
                    state: CommandState::Settled {
                        exit_code: 124,
                        cause: SettlementCause::Deadline,
                    },
                },
                "projection-command",
                ObservationContext {
                    label: 1,
                    labelled: false,
                    has_started: true,
                    wait: Duration::from_secs(2),
                },
                &cx,
                started,
            );
            assert_eq!(
                timed.termination,
                ToolTermination::TimedOut {
                    after_ns: 2_000_000_000
                }
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn semantic_projection_primitive_uses_real_session_cut_and_only_owning_call() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    use aiperf_workloads::agent::api::environment::SecretValue;
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened
                .task
                .retain_diagnostic_redactions(&[SecretValue::new("ab-private")])
                .unwrap();
            let scope = aiperf_core::model::exchange::redact::PersistenceSecrets::default();
            opened.task.bind_persistence_secrets(scope.clone()).unwrap();
            opened.task.activate_agent(None).unwrap();
            mechanism.push_command(FakeCommand {
                stdout: b"ab-private".to_vec(),
                ..Default::default()
            });
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 2);
            let tool = call("bash", r#"{"command":"printf fixture"}"#);
            // Explicit producer fixture for this projection-only test, not a
            // fallback runtime identity when no recorder is present.
            let planned_seq = 7;
            scope
                .register_tool_owner(planned_seq, "fixture-session", tool.call_id.as_str())
                .unwrap();
            let started = clock.now_ns();
            let command = opened
                .task
                .command(CommandPurpose::Agent, vec!["probe".into()])
                .unwrap();
            let deadline = Deadline::from_timeout(clock.clone(), Duration::from_secs(2));
            let mut session = opened.task.start(command, &deadline).await.unwrap();
            let observation = session.observe(Duration::from_secs(1)).await.unwrap();
            assert_eq!(observation.stdout, b"ab-private");
            // Exercise the semantic projection primitive with an explicit
            // producer identity, the same view production dispatch carries.
            let stop = CancelLatch::new();
            let cx = ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: Some(planned_seq),
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            let outcome = dispatcher.observed(
                &tool,
                observation,
                session.command_id(),
                ObservationContext {
                    label: 1,
                    labelled: false,
                    has_started: true,
                    wait: Duration::from_secs(1),
                },
                &cx,
                started,
            );
            assert_eq!(
                outcome.output.as_ref(),
                b"ae",
                "semantic model head/tail bytes are not task-redacted"
            );
            assert_eq!(outcome.raw_output_bytes, 10);
            assert!(
                scope
                    .withholds_tool(planned_seq, "fixture-session")
                    .unwrap()
            );
            assert!(
                !scope
                    .withholds_tool(planned_seq, "unrelated-session")
                    .unwrap()
            );
            assert_eq!(
                scope.snapshot().unwrap().redact_text("a e assistant"),
                "a e assistant",
                "no short global needles"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn shared_provider_setup_refuses_missing_authored_context_without_guessing_root() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(NoCommands {
                context: None,
                attachments: Cell::new(0),
                deletions: Cell::new(0),
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            // No runtime may reach provider setup without an authored context
            // or an explicit request to resolve one from the task.
            let result = try_open_fixture(mechanism.clone(), clock).await;
            assert!(matches!(result, Err(TaskRuntimeError::Admission)));
            assert_eq!(mechanism.attachments.get(), 0);
            assert_eq!(mechanism.deletions.get(), 1, "failed open cleans its task");
        })
        .await;
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn a_mid_restart_command_fails_without_losing_the_session() {
    use crate::execution::task_runtime::test_support::{FakeCommand, FakeMechanism};
    tokio::task::LocalSet::new()
        .run_until(async {
            let mechanism = Rc::new(FakeMechanism::new());
            mechanism.set_context(authored_context());
            mechanism.push_command(FakeCommand {
                stdout: b"partial".to_vec(),
                is_held: true,
                omit_terminal: true,
                ..Default::default()
            });
            let clock: Rc<dyn Clock> =
                crate::execution::environment::test_clock::FixtureClock::new();
            let opened = open_fixture(mechanism.clone(), clock.clone()).await;
            opened.task.activate_agent(None).unwrap();
            let dispatcher = TaskToolDispatcher::new(opened.task.clone(), clock.clone(), 4096);
            let stop = CancelLatch::new();
            let cx = || ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
            };
            let running = dispatcher
                .dispatch(&call("bash", r#"{"command":"work"}"#), &cx())
                .await;
            assert!(matches!(
                running.termination,
                ToolTermination::Running { .. }
            ));
            // The container restarts beneath the live command: the helper
            // dies mid-flight and the command fails with its partial output,
            // never as container loss.
            mechanism.restart();
            mechanism.release();
            let failed = dispatcher.dispatch(&call("bash_poll", "{}"), &cx()).await;
            assert_eq!(failed.termination, ToolTermination::Exited { code: 125 });
            assert!(String::from_utf8_lossy(&failed.output).contains("partial"));
            // A command admitted while the restarted container is still down
            // fails naturally; the session is not lost.
            mechanism.set_readiness(true, false);
            let attachments = mechanism.attachments();
            let down = dispatcher
                .dispatch(&call("bash", r#"{"command":"during restart"}"#), &cx())
                .await;
            assert_eq!(down.termination, ToolTermination::Exited { code: 125 });
            assert_eq!(mechanism.attachments(), attachments);
            // The restart settled: the next command re-binds and runs.
            mechanism.set_readiness(true, true);
            mechanism.push_command(FakeCommand {
                stdout: b"rebound".to_vec(),
                ..Default::default()
            });
            let next = dispatcher
                .dispatch(&call("bash", r#"{"command":"after restart"}"#), &cx())
                .await;
            assert_eq!(next.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(next.output, "rebound");
            assert_eq!(
                mechanism.commands().len(),
                2,
                "failed commands never replay"
            );
            opened.guard.close().await.unwrap();
        })
        .await;
}
