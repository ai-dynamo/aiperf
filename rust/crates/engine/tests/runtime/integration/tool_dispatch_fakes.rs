// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract coverage for deterministic environment-aware tool dispatch fakes.

use std::rc::Rc;

use async_trait::async_trait;
use bytes::Bytes;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use aiperf_workloads::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::graph::tools::agent::{
    AgentInvocationEnvironment, AgentInvocationIdentity, AgentInvocationLeaseFactoryFactory,
    AgentInvocationRequest, AgentInvocationWorkspace, InMemoryAgentInvocationLeaseFactoryFactory,
};
use aiperf_workloads::graph::tools::{
    CommandDisposition, EnvironmentToolDispatcher, ToolCommandPolicy, ToolCommandResult,
    ToolDispatchContext, ToolDispatchError, ToolDispatchRequest, ToolDispatcher, ToolSandbox,
    ToolSandboxError, TraceOpenContext, close_trace_preserving_primary,
};

use tokio::sync::Notify;

struct AllowAll;

impl ToolCommandPolicy for AllowAll {
    fn evaluate(
        &self,
        _command: &str,
    ) -> Result<CommandDisposition, aiperf_workloads::graph::tools::TraceEnvironmentError> {
        Ok(CommandDisposition::Execute)
    }
}

struct CloseFailsSandbox;

#[async_trait(?Send)]
impl ToolSandbox for CloseFailsSandbox {
    async fn open(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn run(
        &self,
        _command: &str,
        _timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        Ok(ToolCommandResult::completed(0, Bytes::new()))
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        Err(ToolSandboxError::new("close failed"))
    }
}

struct BlockingSandbox {
    events: std::cell::RefCell<Vec<String>>,
    first_started: Rc<Notify>,
    release_first: Rc<Notify>,
}

#[async_trait(?Send)]
impl ToolSandbox for BlockingSandbox {
    async fn open(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn run(
        &self,
        command: &str,
        _timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        self.events.borrow_mut().push(format!("start:{command}"));
        if command == "first" {
            self.first_started.notify_one();
            self.release_first.notified().await;
        }
        self.events.borrow_mut().push(format!("done:{command}"));
        Ok(ToolCommandResult::completed(0, Bytes::new()))
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn queued_shared_command_is_refused_after_root_closes() {
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let first_started = Rc::new(Notify::new());
            let release_first = Rc::new(Notify::new());
            let sandbox = Rc::new(BlockingSandbox {
                events: std::cell::RefCell::new(Vec::new()),
                first_started: first_started.clone(),
                release_first: release_first.clone(),
            });
            let dispatcher: Rc<dyn ToolDispatcher> = Rc::new(EnvironmentToolDispatcher::new(
                sandbox.clone(),
                Rc::new(AllowAll),
            ));
            let factory = InMemoryAgentInvocationLeaseFactoryFactory
                .create("trace", dispatcher)
                .expect("trace owns one dispatcher");
            let root_identity = AgentInvocationIdentity {
                run_id: "run".into(),
                trajectory_id: "trajectory".into(),
                invocation_id: "root".into(),
                parent_invocation_id: None,
            };
            let root_request = AgentInvocationRequest {
                identity: root_identity.clone(),
                environment: AgentInvocationEnvironment::Isolated,
                workspace: AgentInvocationWorkspace::Root,
            };
            let mut root = factory
                .begin_open(&root_request, None)
                .expect("root begins")
                .open()
                .await
                .expect("root opens");
            let shared_request = AgentInvocationRequest {
                identity: AgentInvocationIdentity {
                    invocation_id: "child".into(),
                    parent_invocation_id: Some("root".into()),
                    ..root_identity
                },
                environment: AgentInvocationEnvironment::Shared,
                workspace: AgentInvocationWorkspace::Root,
            };
            let child = factory
                .begin_open(&shared_request, Some(root.as_ref()))
                .expect("shared child begins")
                .open()
                .await
                .expect("shared child opens");
            let root_dispatcher = root.dispatcher();
            let first = tokio::task::spawn_local(async move {
                root_dispatcher
                    .dispatch(
                        ToolDispatchRequest::new("first", "first"),
                        &ToolDispatchContext::default(),
                    )
                    .await
            });
            first_started.notified().await;
            let child_dispatcher = child.dispatcher();
            let queued = tokio::task::spawn_local(async move {
                child_dispatcher
                    .dispatch(
                        ToolDispatchRequest::new("second", "second"),
                        &ToolDispatchContext::default(),
                    )
                    .await
            });
            tokio::task::yield_now().await;
            assert_eq!(sandbox.events.borrow().as_slice(), ["start:first"]);
            assert!(
                !queued.is_finished(),
                "child waits on the held command gate"
            );
            root.close()
                .await
                .expect("root closes while child command waits");
            release_first.notify_one();
            first
                .await
                .expect("already-started command joins")
                .expect("first completes");
            let error = queued
                .await
                .expect("queued command joins")
                .expect_err("closed ancestor fences command at sandbox gate");
            assert!(error.to_string().contains("ancestor closed"), "{error}");
            assert_eq!(
                sandbox.events.borrow().as_slice(),
                ["start:first", "done:first"]
            );
        })
        .await;
}

struct FakeSandbox {
    events: std::cell::RefCell<Vec<String>>,
    results: std::cell::RefCell<Vec<ToolCommandResult>>,
}

#[tokio::test(flavor = "current_thread")]
async fn primary_dispatch_error_wins_over_a_close_error() {
    // This catches a lifecycle wrapper that hides an actionable command failure
    // behind a secondary cleanup failure.
    let dispatcher = EnvironmentToolDispatcher::new(Rc::new(CloseFailsSandbox), Rc::new(AllowAll));
    let trace = TraceIdentity {
        run_id: "run".into(),
        trajectory_id: "trajectory".into(),
        trace_id: "trace".into(),
    };
    let error = close_trace_preserving_primary(
        &dispatcher,
        &trace,
        Err(ToolDispatchError::new("primary dispatch failed")),
    )
    .await
    .expect_err("primary failure survives cleanup");
    assert_eq!(error.to_string(), "primary dispatch failed");
}

#[async_trait(?Send)]
impl ToolSandbox for FakeSandbox {
    async fn open(&self) -> Result<(), ToolSandboxError> {
        self.events.borrow_mut().push("open".into());
        Ok(())
    }

    async fn run(
        &self,
        command: &str,
        _timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        self.events.borrow_mut().push(format!("run:{command}"));
        Ok(self.results.borrow_mut().remove(0))
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        self.events.borrow_mut().push("recycle".into());
        Ok(())
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        self.events.borrow_mut().push("close".into());
        Ok(())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dispatcher_continues_after_timeout_when_fake_recycles() {
    // This catches a dispatcher that treats a terminal timeout as infrastructure
    // failure, skips recycle, or permits the following command to overtake it.
    let sandbox = Rc::new(FakeSandbox {
        events: std::cell::RefCell::new(Vec::new()),
        results: std::cell::RefCell::new(vec![
            ToolCommandResult::timed_out(Bytes::from_static(b"first")),
            ToolCommandResult::completed(0, Bytes::from_static(b"second")),
        ]),
    });
    let dispatcher = EnvironmentToolDispatcher::new(sandbox.clone(), Rc::new(AllowAll));
    let trace = TraceIdentity {
        run_id: "run".into(),
        trajectory_id: "trajectory".into(),
        trace_id: "trace".into(),
    };
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let segments = LayeredSegmentStore::default();
    let run_identity = ReplayRunIdentity::mint(aiperf_core::rng::RngRoot::new(Some(1)), "fake");
    let invocation =
        TraceAgentInvocationContext::from_replay_label(run_identity.label(), &trace, 0);
    dispatcher
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: None,
            workspace: None,
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .expect("sandbox opens");

    let first = dispatcher
        .dispatch(
            ToolDispatchRequest::new("first", "slow"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("timeout is a terminal command result");
    let second = dispatcher
        .dispatch(
            ToolDispatchRequest::new("second", "fast"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("successful recycle permits the following command");
    dispatcher
        .close_trace(&trace)
        .await
        .expect("sandbox closes");

    assert!(first.is_timed_out);
    assert_eq!(second.output, Bytes::from_static(b"second"));
    assert_eq!(
        sandbox.events.borrow().clone(),
        ["open", "run:slow", "recycle", "run:fast", "close"]
    );
}

#[tokio::test(flavor = "current_thread")]
async fn dispatcher_serializes_concurrent_commands_for_one_trace() {
    // This catches a dispatcher that lets a second call enter the same
    // persistent sandbox before a prior command has completed.
    let local = tokio::task::LocalSet::new();
    local
        .run_until(async {
            let first_started = Rc::new(Notify::new());
            let release_first = Rc::new(Notify::new());
            let sandbox = Rc::new(BlockingSandbox {
                events: std::cell::RefCell::new(Vec::new()),
                first_started: first_started.clone(),
                release_first: release_first.clone(),
            });
            let dispatcher = Rc::new(EnvironmentToolDispatcher::new(
                sandbox.clone(),
                Rc::new(AllowAll),
            ));
            let first_dispatcher = dispatcher.clone();
            let first = tokio::task::spawn_local(async move {
                first_dispatcher
                    .dispatch(
                        ToolDispatchRequest::new("first", "first"),
                        &ToolDispatchContext::default(),
                    )
                    .await
            });
            first_started.notified().await;
            let second_dispatcher = dispatcher.clone();
            let second = tokio::task::spawn_local(async move {
                second_dispatcher
                    .dispatch(
                        ToolDispatchRequest::new("second", "second"),
                        &ToolDispatchContext::default(),
                    )
                    .await
            });
            tokio::task::yield_now().await;
            assert_eq!(sandbox.events.borrow().as_slice(), ["start:first"]);
            release_first.notify_one();
            first
                .await
                .expect("first task joins")
                .expect("first command succeeds");
            second
                .await
                .expect("second task joins")
                .expect("second command succeeds");
            assert_eq!(
                sandbox.events.borrow().as_slice(),
                ["start:first", "done:first", "start:second", "done:second"]
            );
        })
        .await;
}
