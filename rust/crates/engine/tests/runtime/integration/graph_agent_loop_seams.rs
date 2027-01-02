// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Behavioral coverage for the worker-local recorded-agent loop seams.

use bytes::Bytes;
use std::rc::Rc;

use aiperf_core::model::graph::driver::{AgentContinuationSpec, TraceDriverSpec};
use aiperf_workloads::graph::tools::agent::{
    AgentInvocationEnvironment, AgentInvocationIdentity, AgentInvocationLeaseFactoryFactory,
    AgentInvocationRequest, AgentInvocationWorkspace, AgentResponseSource, AgentResponseStore,
    AgentTrajectorySinkFactory, AgentTurnCoordinator, DelegatedInvocationTerminal,
    InMemoryAgentInvocationLeaseFactoryFactory, InMemoryAgentResponseStore,
    InMemoryAgentTrajectorySink, InMemoryAgentTrajectorySinkFactory,
    InMemoryInvocationLeaseFactory, deterministic_delegated_join_order,
};
use aiperf_workloads::graph::tools::test_support::{
    AgentTurn, InMemoryAgentObservationFormatter, InMemoryAgentToolCallDecoder,
    InMemoryToolDispatcher, ResponseSelection, StaticAgentTurnCoordinator,
};
use aiperf_workloads::graph::tools::{AgentToolCall, ToolDispatchResult, ToolDispatcher};
use aiperf_workloads::graph::tools::{
    RecordedReplayTraceProgramDriverFactory, TraceProgramDriverFactory,
};

#[tokio::test(flavor = "current_thread")]
async fn fake_live_loop_reuses_original_wire_and_correlates_tool_results() {
    // This catches a dispatcher or coordinator that drops the original response
    // bytes, loses copied-context attribution, or attaches a tool result to the
    // wrong provider call.
    let mut response_store = InMemoryAgentResponseStore::default();
    let mut trajectory = InMemoryAgentTrajectorySink::default();
    let leases = InMemoryInvocationLeaseFactory::default();
    let root_dispatcher: Rc<dyn ToolDispatcher> = Rc::new(InMemoryToolDispatcher::from_results([
        ToolDispatchResult::completed("call-1", 0, Bytes::from_static(b"tool output")),
    ]));
    let lifecycle_factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace-loop", root_dispatcher)
        .expect("trace creates one lifecycle owner");
    let mut lifecycle_opening = lifecycle_factory
        .begin_open(
            &AgentInvocationRequest {
                identity: AgentInvocationIdentity {
                    run_id: "run-loop".into(),
                    trajectory_id: "trajectory-loop".into(),
                    invocation_id: "trace-loop::root".into(),
                    parent_invocation_id: None,
                },
                environment: AgentInvocationEnvironment::Isolated,
                workspace: AgentInvocationWorkspace::Root,
            },
            None,
        )
        .expect("root lifecycle opening begins");
    let mut lifecycle_lease = lifecycle_opening
        .open()
        .await
        .expect("root lifecycle lease opens");
    let original = response_store
        .intern(
            AgentResponseSource::Recorded,
            Bytes::from_static(br#"{"tool_calls":[{"id":"call-1"}]}"#),
        )
        .expect("fake store interns original response");
    let decoder = InMemoryAgentToolCallDecoder::from_call_batches([
        vec![AgentToolCall {
            call_id: "call-1".into(),
            command: "echo tool".into(),
        }],
        vec![],
    ]);
    let formatter = InMemoryAgentObservationFormatter;
    let mut coordinator = StaticAgentTurnCoordinator::new([
        AgentTurn::new(
            ResponseSelection::Inline {
                source: AgentResponseSource::Recorded,
                wire: Bytes::from_static(br#"{"tool_calls":[{"id":"call-1"}]}"#),
            },
            false,
        ),
        AgentTurn::new(ResponseSelection::Reuse(original), false),
    ]);

    let trace = coordinator
        .run(
            &mut response_store,
            &mut trajectory,
            &leases,
            lifecycle_lease.as_ref(),
            &decoder,
            &formatter,
        )
        .await
        .expect("fake recorded loop completes");

    assert_eq!(
        trace.dispatched_response_wires[0].as_ref(),
        br#"{"tool_calls":[{"id":"call-1"}]}"#
    );
    assert_eq!(
        trace.dispatched_response_wires[1].as_ref(),
        br#"{"tool_calls":[{"id":"call-1"}]}"#
    );
    assert_eq!(trace.copied_context_turns, vec![1]);
    assert_eq!(trace.tool_results.len(), 1);
    assert_eq!(trace.tool_results[0].call_id, "call-1");
    assert_eq!(trace.tool_results[0].output.as_ref(), b"tool output");
    assert_eq!(
        trace.observations,
        [Bytes::from_static(b"call-1:tool output")]
    );
    assert_eq!(
        trace.subsequent_dispatch_prompts,
        [Bytes::from_static(
            b"{\"tool_calls\":[{\"id\":\"call-1\"}]}\ncall-1:tool output"
        )]
    );
    assert_eq!(
        trace.dispatched_prompt_bytes,
        u64::try_from(trace.subsequent_dispatch_prompts[0].len()).expect("prompt length fits u64")
    );
    lifecycle_lease
        .close()
        .await
        .expect("loop lifecycle lease closes");
}

#[test]
fn trajectory_sink_factory_retains_distinct_trace_identities() {
    let sink = InMemoryAgentTrajectorySinkFactory
        .create("run-1", "trajectory-1", "invocation-1")
        .expect("factory creates a trace-local sink");
    let trace = sink.snapshot();
    assert_eq!(trace.run_id, "run-1");
    assert_eq!(trace.trajectory_id, "trajectory-1");
    assert_eq!(trace.invocation_id, "invocation-1");
}

#[tokio::test(flavor = "current_thread")]
async fn delegated_leases_share_only_the_parent_dispatcher_and_join_in_authored_order() {
    let root_dispatcher: Rc<dyn ToolDispatcher> = Rc::new(InMemoryToolDispatcher::default());
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace-root", root_dispatcher.clone())
        .expect("trace owns one lifecycle lease factory");
    let root_identity = AgentInvocationIdentity {
        run_id: "run-1".into(),
        trajectory_id: "trajectory-root".into(),
        invocation_id: "root".into(),
        parent_invocation_id: None,
    };
    let mut root_opening = factory
        .begin_open(
            &AgentInvocationRequest {
                identity: root_identity.clone(),
                environment: AgentInvocationEnvironment::Isolated,
                workspace: AgentInvocationWorkspace::Root,
            },
            None,
        )
        .expect("root lifecycle opening begins");
    let mut root = root_opening
        .open()
        .await
        .expect("root invocation receives a lease");
    assert!(!Rc::ptr_eq(&root_dispatcher, &root.dispatcher()));
    let child_identity = AgentInvocationIdentity {
        run_id: "run-1".into(),
        trajectory_id: "trajectory-child".into(),
        invocation_id: "child".into(),
        parent_invocation_id: Some("root".into()),
    };
    let mut child_opening = factory
        .begin_open(
            &AgentInvocationRequest {
                identity: child_identity.clone(),
                environment: AgentInvocationEnvironment::Shared,
                workspace: AgentInvocationWorkspace::Root,
            },
            Some(root.as_ref()),
        )
        .expect("shared child lifecycle opening begins");
    let mut child = child_opening
        .open()
        .await
        .expect("shared child borrows its parent lease");
    assert!(!Rc::ptr_eq(&root.dispatcher(), &child.dispatcher()));
    let isolated_factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace-isolated", Rc::new(InMemoryToolDispatcher::default()))
        .expect("independent trace owns a separate lifecycle lease factory");
    let mut isolated_opening = isolated_factory
        .begin_open(
            &AgentInvocationRequest {
                identity: AgentInvocationIdentity {
                    run_id: "run-1".into(),
                    trajectory_id: "trajectory-isolated".into(),
                    invocation_id: "isolated".into(),
                    parent_invocation_id: None,
                },
                environment: AgentInvocationEnvironment::Isolated,
                workspace: AgentInvocationWorkspace::Root,
            },
            None,
        )
        .expect("isolated lifecycle opening begins");
    let mut isolated = isolated_opening
        .open()
        .await
        .expect("isolated invocation receives its own dispatcher");
    assert!(!Rc::ptr_eq(&root.dispatcher(), &isolated.dispatcher()));

    let ordered = deterministic_delegated_join_order(vec![
        DelegatedInvocationTerminal {
            identity: child_identity,
            join_ordinal: 1,
        },
        DelegatedInvocationTerminal {
            identity: root_identity,
            join_ordinal: 0,
        },
    ])
    .expect("authored ordinals produce deterministic joins");
    assert_eq!(ordered[0].identity.invocation_id, "root");
    child.close().await.expect("child closes before parent");
    isolated.close().await.expect("isolated child closes");
    root.close().await.expect("parent closes after child");
}

#[test]
fn recorded_driver_refuses_load_resume_and_delegation_before_provisioning() {
    for spec in [
        TraceDriverSpec::recorded_replay().with_continuation(AgentContinuationSpec::Load {
            trajectory: "prior-trajectory".into(),
        }),
        TraceDriverSpec::recorded_replay().with_continuation(AgentContinuationSpec::Resume {
            checkpoint: "prior-checkpoint".into(),
        }),
        TraceDriverSpec::recorded_replay().with_delegation(),
        {
            let mut spec = TraceDriverSpec::recorded_replay();
            spec.data = [("unexpected".into(), serde_json::Value::Null)]
                .into_iter()
                .collect();
            spec
        },
    ] {
        let error = RecordedReplayTraceProgramDriverFactory::recorded_only()
            .capabilities(&spec)
            .expect_err("recorded replay supports fresh, non-delegated invocations only");
        assert!(error.to_string().contains("recorded_replay"));
    }
}
