// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral factory composition through the public dispatcher boundary.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_workloads::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use aiperf_workloads::graph::supplement::TraceBackendIdentity;
use aiperf_workloads::graph::tools::*;
use async_trait::async_trait;
use bytes::Bytes;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Ready,
    RecipeRefused,
    CreateRefused,
    OpenRefused,
}

#[derive(Clone)]
struct Snapshot {
    trace: TraceIdentity,
    environment: ResolvedTraceEnvironment,
    run_label: String,
    root: Option<PathBuf>,
    clock_address: usize,
    output_limit: usize,
}

#[derive(Default)]
struct State {
    snapshot: Option<Snapshot>,
    events: Vec<&'static str>,
}

struct FixtureFactory {
    state: Arc<Mutex<State>>,
    mode: Mode,
    has_network_disabled: bool,
}

impl ToolSandboxFactory for FixtureFactory {
    fn capabilities(&self) -> ToolSandboxCapabilities {
        ToolSandboxCapabilities {
            has_persistent_workspace: true,
            has_workspace_materialization: true,
            has_network_disabled: self.has_network_disabled,
            has_timeout_recycle: true,
        }
    }

    fn validate_recipe(
        &self,
        environment: &ResolvedTraceEnvironment,
    ) -> Result<(), ToolSandboxError> {
        assert_eq!(environment.image, format!("sha256:{}", "a".repeat(64)));
        self.state.lock().unwrap().events.push("validate");
        if self.mode == Mode::RecipeRefused {
            return Err(ToolSandboxError::new("fixture refused recipe"));
        }
        Ok(())
    }

    fn create(
        &self,
        context: SandboxCreateContext<'_>,
    ) -> Result<Rc<dyn ToolSandbox>, ToolSandboxError> {
        let root = context.workspace_root.map(std::path::Path::to_path_buf);
        let mut state = self.state.lock().unwrap();
        state.events.push("create");
        state.snapshot = Some(Snapshot {
            trace: context.trace.clone(),
            environment: context.environment.clone(),
            run_label: context.run_label.into(),
            root: root.clone(),
            clock_address: Rc::as_ptr(context.clock) as *const () as usize,
            output_limit: context.output_limit,
        });
        drop(state);
        if self.mode == Mode::CreateRefused {
            return Err(ToolSandboxError::new("fixture refused construction"));
        }
        Ok(Rc::new(FixtureSandbox {
            state: self.state.clone(),
            mode: self.mode,
            root,
            image: context.environment.image.clone(),
            output_limit: context.output_limit,
        }))
    }
}

struct FixtureSandbox {
    state: Arc<Mutex<State>>,
    mode: Mode,
    root: Option<PathBuf>,
    image: String,
    output_limit: usize,
}

#[async_trait(?Send)]
impl ToolSandbox for FixtureSandbox {
    fn backend_identity(&self) -> TraceBackendIdentity {
        TraceBackendIdentity::Docker(self.image.clone())
    }

    async fn open(&self) -> Result<(), ToolSandboxError> {
        assert!(self.root.as_ref().unwrap().is_dir());
        self.state.lock().unwrap().events.push("open");
        if self.mode == Mode::OpenRefused {
            return Err(ToolSandboxError::new("fixture refused open"));
        }
        Ok(())
    }

    async fn run(
        &self,
        command: &str,
        timeout_ns: Option<u64>,
    ) -> Result<ToolCommandResult, ToolSandboxError> {
        assert_eq!(command, "printf hello");
        assert_eq!(timeout_ns, Some(17));
        self.state.lock().unwrap().events.push("run");
        let bytes = b"custom";
        Ok(ToolCommandResult {
            output: Bytes::copy_from_slice(&bytes[..bytes.len().min(self.output_limit)]),
            exit_code: 0,
            duration_ns: 0,
            is_timed_out: false,
            is_output_truncated: bytes.len() > self.output_limit,
        })
    }

    async fn recycle(&self) -> Result<(), ToolSandboxError> {
        self.state.lock().unwrap().events.push("recycle");
        Ok(())
    }

    async fn close(&self) -> Result<(), ToolSandboxError> {
        self.state.lock().unwrap().events.push("close");
        Ok(())
    }
}

fn environment() -> ResolvedTraceEnvironment {
    ResolvedTraceEnvironment {
        kind: EnvironmentRecipe::Imported,
        backend: ToolExecutionBackend::Docker,
        image: format!("sha256:{}", "a".repeat(64)),
        platform: None,
        workspace: WorkspaceSpec {
            files: Vec::new(),
            workdir: "/workspace".into(),
            interpreter: vec!["sh".into(), "-c".into()],
            mount_workspace: true,
            command_timeout_ns: 1_000_000,
        },
        lifecycle: ContainerLifecycleBounds::default(),
        user: None,
        environment: BTreeMap::new(),
        resources: None,
        network: RestoredNetwork::Disabled,
    }
}

fn factory(
    state: Arc<Mutex<State>>,
    mode: Mode,
    has_network_disabled: bool,
) -> NativeToolDispatcherFactory {
    NativeToolDispatcherFactory::with_runtime_factory(1024, |_, _| {
        panic!("an injected factory must never fall back to the stock runtime")
    })
    .with_output_limit(4)
    .with_sandbox_factory(Arc::new(FixtureFactory {
        state,
        mode,
        has_network_disabled,
    }))
}

#[tokio::test(flavor = "current_thread")]
async fn injected_factory_preserves_context_policy_identity_and_cleanup_without_fallback() {
    for mode in [
        Mode::Ready,
        Mode::RecipeRefused,
        Mode::CreateRefused,
        Mode::OpenRefused,
    ] {
        let state = Arc::new(Mutex::new(State::default()));
        let environment = environment();
        let trace = TraceIdentity {
            run_id: "factory-run".into(),
            trajectory_id: "factory-trajectory".into(),
            trace_id: "factory-trace".into(),
        };
        let invocation = TraceAgentInvocationContext::from_replay_label("factory-scope", &trace, 0);
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
        let dispatcher = factory(state.clone(), mode, true)
            .create(&trace.trace_id)
            .unwrap();
        let context = ToolDispatchContext {
            timeout_ns: Some(17),
        };
        assert!(
            dispatcher
                .dispatch(ToolDispatchRequest::new("early", "printf hello"), &context)
                .await
                .is_err()
        );
        let opened = dispatcher
            .open_trace(TraceOpenContext {
                trace: &trace,
                environment: Some(&environment),
                workspace: Some(&environment.workspace),
                clock: &clock,
                segments: &segments,
                invocation: &invocation,
            })
            .await;
        if mode == Mode::RecipeRefused {
            assert!(opened.unwrap_err().to_string().contains("refused recipe"));
            assert!(state.lock().unwrap().snapshot.is_none());
            dispatcher.close_trace(&trace).await.unwrap();
            assert_eq!(state.lock().unwrap().events, ["validate"]);
            continue;
        }
        let snapshot = state.lock().unwrap().snapshot.clone().unwrap();
        assert_eq!(snapshot.trace, trace);
        assert_eq!(snapshot.environment, environment);
        assert_eq!(snapshot.run_label, invocation.cleanup_label());
        assert_eq!(
            snapshot.clock_address,
            Rc::as_ptr(&clock) as *const () as usize
        );
        assert_eq!(snapshot.output_limit, 4);
        let root = snapshot.root.unwrap();
        if mode == Mode::Ready {
            opened.unwrap();
            assert!(root.is_dir());
            assert_eq!(
                dispatcher.backend_identity(),
                TraceBackendIdentity::Docker(environment.image.clone())
            );
            let refused = dispatcher
                .dispatch(
                    ToolDispatchRequest::new("blocked", "nohup sleep 100 &"),
                    &context,
                )
                .await
                .unwrap();
            assert!(refused.is_synthetic_observation);
            assert_eq!(state.lock().unwrap().events, ["validate", "create", "open"]);
            let result = dispatcher
                .dispatch(
                    ToolDispatchRequest::new("executed", "printf hello"),
                    &context,
                )
                .await
                .unwrap();
            assert_eq!(result.output.as_ref(), b"cust");
            assert!(result.is_output_truncated);
            assert!(!result.is_synthetic_observation);
        } else {
            assert!(opened.is_err());
            assert_eq!(root.is_dir(), mode == Mode::OpenRefused);
            assert!(
                dispatcher
                    .dispatch(
                        ToolDispatchRequest::new("after-failure", "printf hello"),
                        &context
                    )
                    .await
                    .is_err()
            );
        }
        dispatcher.close_trace(&trace).await.unwrap();
        assert!(!root.exists());
        assert!(
            dispatcher
                .dispatch(
                    ToolDispatchRequest::new("after-close", "printf hello"),
                    &context
                )
                .await
                .is_err()
        );
        let expected: &[&str] = match mode {
            Mode::Ready => &["validate", "create", "open", "run", "close"],
            Mode::RecipeRefused => &["validate"],
            Mode::CreateRefused => &["validate", "create"],
            Mode::OpenRefused => &["validate", "create", "open", "close"],
        };
        assert_eq!(state.lock().unwrap().events.as_slice(), expected);
    }
}

#[tokio::test(flavor = "current_thread")]
async fn insufficient_factory_capabilities_refuse_before_construction() {
    let state = Arc::new(Mutex::new(State::default()));
    let environment = environment();
    let trace = TraceIdentity {
        run_id: "factory-run".into(),
        trajectory_id: "factory-trajectory".into(),
        trace_id: "factory-trace".into(),
    };
    let invocation = TraceAgentInvocationContext::from_replay_label("factory-scope", &trace, 0);
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let segments = aiperf_core::segment_store::LayeredSegmentStore::default();
    let dispatcher = factory(state.clone(), Mode::Ready, false)
        .create(&trace.trace_id)
        .unwrap();
    let failure = dispatcher
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: Some(&environment),
            workspace: Some(&environment.workspace),
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .unwrap_err();
    assert!(failure.to_string().contains("disabled network"));
    assert!(state.lock().unwrap().events.is_empty());
    dispatcher.close_trace(&trace).await.unwrap();
}
