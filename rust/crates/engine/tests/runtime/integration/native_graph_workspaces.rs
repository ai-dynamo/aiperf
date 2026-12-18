// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#![cfg(feature = "eval")]

//! Dynamic NativeGraph branch-workspace lease contracts.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use aiperf_workloads::graph::driver::{TraceAgentInvocationContext, TraceIdentity};
use aiperf_workloads::graph::tools::agent::{
    AgentInvocationEnvironment, AgentInvocationIdentity, AgentInvocationLeaseFactoryFactory,
    AgentInvocationRequest, AgentInvocationWorkspace, AgentInvocationWorkspaceCandidate,
    InMemoryAgentInvocationLeaseFactoryFactory,
};
use aiperf_workloads::graph::tools::test_support::InMemoryToolDispatcher;
use aiperf_workloads::graph::tools::{
    ToolDispatchContext, ToolDispatchRequest, ToolDispatcher, TraceOpenContext,
};

/// A selected branch receives an isolated child lease, while a cancelled loser
/// cannot publish a candidate for the parent merge. Candidate content identity
/// is minted only by the completed child lease, never supplied by the caller.
#[tokio::test(flavor = "current_thread")]
async fn cancelled_branch_workspace_cannot_publish_a_candidate_before_parent_merge() {
    let root_dispatcher: Rc<dyn ToolDispatcher> = Rc::new(InMemoryToolDispatcher::default());
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace", root_dispatcher)
        .expect("trace creates one lifecycle owner");
    let root_request = root_request();
    let mut root_opening = factory
        .begin_open(&root_request, None)
        .expect("root opening begins");
    let mut root = root_opening.open().await.expect("root lease opens");

    let selected_request = branch_request("choose-a");
    let cancelled_request = branch_request("choose-b");
    let mut selected_opening = factory
        .begin_open(&selected_request, Some(root.as_ref()))
        .expect("selected branch opening begins");
    let mut cancelled_opening = factory
        .begin_open(&cancelled_request, Some(root.as_ref()))
        .expect("losing branch opening begins");
    let mut selected = selected_opening
        .open()
        .await
        .expect("selected branch opens");
    let mut cancelled = cancelled_opening.open().await.expect("losing branch opens");

    cancelled
        .close()
        .await
        .expect("losing branch closes before merge");
    assert!(
        cancelled
            .complete_workspace()
            .await
            .expect_err("cancelled branch cannot publish a merge candidate")
            .to_string()
            .contains("closed")
    );

    let candidate = selected
        .complete_workspace()
        .await
        .expect("selected child completion succeeds")
        .expect("isolated branch produces one candidate");
    assert_eq!(candidate.id(), "choose-a");
    assert!(candidate.digest().as_str().starts_with("blake3:"));
    selected
        .close()
        .await
        .expect("selected child closes before merge");
    root.close().await.expect("parent closes after children");
}

#[tokio::test(flavor = "current_thread")]
async fn isolated_child_cannot_claim_root_dispatcher_or_execute_unprovisioned_tools() {
    let root_dispatcher: Rc<dyn ToolDispatcher> = Rc::new(InMemoryToolDispatcher::from_results([
        aiperf_workloads::graph::tools::ToolDispatchResult::completed(
            "root-call",
            0,
            bytes::Bytes::from_static(b"root result"),
        ),
    ]));
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace", root_dispatcher.clone())
        .expect("trace creates one lifecycle owner");
    let request = root_request();
    let child = branch_request("choose-a");
    assert!(
        factory
            .begin_open(&child, None)
            .err()
            .is_some_and(|error| error.to_string().contains("requires a parent lease"))
    );
    let mut opening = factory
        .begin_open(&request, None)
        .expect("root opens first");
    let mut root = opening.open().await.expect("root owns its dispatcher");
    assert!(!Rc::ptr_eq(&root_dispatcher, &root.dispatcher()));
    assert!(
        factory
            .begin_open(&request, None)
            .err()
            .is_some_and(|error| error.to_string().contains("already issued"))
    );
    let mut opening = factory
        .begin_open(&child, Some(root.as_ref()))
        .expect("isolated child opens after root");
    let mut selected = opening
        .open()
        .await
        .expect("child owns refusing dispatcher");
    assert!(!Rc::ptr_eq(&root.dispatcher(), &selected.dispatcher()));
    let error = selected
        .dispatcher()
        .dispatch(
            ToolDispatchRequest::new("root-call", "echo unavailable"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect_err("child must refuse tool execution without provisioning");
    assert!(
        error
            .to_string()
            .contains("isolated child tool dispatch requires a provisioned environment")
    );
    assert!(
        selected
            .complete_workspace()
            .await
            .expect_err("failed child tool stage cannot publish a merge candidate")
            .to_string()
            .contains("after tool dispatch failed")
    );
    let root_result = root
        .dispatcher()
        .dispatch(
            ToolDispatchRequest::new("root-call", "echo root"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("child refusal must leave root command untouched");
    assert_eq!(root_result.output.as_ref(), b"root result");
    selected
        .close()
        .await
        .expect("child closes without a candidate");
    root.close().await.expect("root closes");
}

#[tokio::test(flavor = "current_thread")]
async fn child_rejects_foreign_or_closed_parent_even_with_matching_identity() {
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace", Rc::new(InMemoryToolDispatcher::default()))
        .expect("trace owns one factory");
    let foreign_factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("foreign-trace", Rc::new(InMemoryToolDispatcher::default()))
        .expect("foreign trace owns a separate factory");
    let request = root_request();
    let mut own_opening = factory.begin_open(&request, None).expect("own root opens");
    let mut own_root = own_opening.open().await.expect("own root lease opens");
    let mut foreign_opening = foreign_factory
        .begin_open(&request, None)
        .expect("foreign root with matching identity opens");
    let mut foreign_root = foreign_opening
        .open()
        .await
        .expect("foreign root lease opens");
    let branch = branch_request("choose-a");
    let shared = AgentInvocationRequest {
        identity: AgentInvocationIdentity {
            parent_invocation_id: Some("trace::root".into()),
            invocation_id: "trace::shared".into(),
            ..request.identity.clone()
        },
        environment: AgentInvocationEnvironment::Shared,
        workspace: AgentInvocationWorkspace::Root,
    };
    let self_parent = AgentInvocationRequest {
        identity: AgentInvocationIdentity {
            parent_invocation_id: Some("trace::root".into()),
            ..request.identity.clone()
        },
        environment: AgentInvocationEnvironment::Shared,
        workspace: AgentInvocationWorkspace::Root,
    };
    let error = factory
        .begin_open(&self_parent, Some(own_root.as_ref()))
        .err()
        .expect("an invocation cannot parent itself");
    assert!(error.to_string().contains("does not own"), "{error}");
    for delegated in [&branch, &shared] {
        let error = factory
            .begin_open(delegated, Some(foreign_root.as_ref()))
            .err()
            .expect("foreign lease cannot authorize this child");
        assert!(error.to_string().contains("does not own"), "{error}");
    }
    let mut pending_shared = factory
        .begin_open(&shared, Some(own_root.as_ref()))
        .expect("shared child begins while parent is open");
    let mut pending_branch = factory
        .begin_open(&branch, Some(own_root.as_ref()))
        .expect("isolated child begins while parent is open");
    let mut live_branch_opening = factory
        .begin_open(&branch_request("choose-live"), Some(own_root.as_ref()))
        .expect("tool-free branch opens before parent closes");
    let mut live_branch = live_branch_opening
        .open()
        .await
        .expect("branch lease opens");
    own_root.close().await.expect("own root closes");
    for opening in [&mut pending_shared, &mut pending_branch] {
        let error = opening
            .open()
            .await
            .err()
            .expect("closed parent fences pending child");
        assert!(error.to_string().contains("parent lease closed"), "{error}");
    }
    assert!(
        live_branch
            .complete_workspace()
            .await
            .expect_err("closed parent fences open child workspace")
            .to_string()
            .contains("parent closed")
    );
    live_branch.close().await.expect("child closes");
    let error = factory
        .begin_open(&branch, Some(own_root.as_ref()))
        .err()
        .expect("closed parent cannot authorize a child");
    assert!(error.to_string().contains("does not own"), "{error}");
    foreign_root.close().await.expect("foreign root closes");
}

#[tokio::test(flavor = "current_thread")]
async fn refused_child_trace_open_fences_its_workspace_candidate() {
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace", Rc::new(InMemoryToolDispatcher::default()))
        .expect("trace owns one factory");
    let request = root_request();
    let mut root_opening = factory.begin_open(&request, None).expect("root opens");
    let mut root = root_opening.open().await.expect("root lease opens");
    let mut child_opening = factory
        .begin_open(&branch_request("choose-open"), Some(root.as_ref()))
        .expect("child opening begins");
    let mut child = child_opening.open().await.expect("child lease opens");
    let trace = TraceIdentity {
        run_id: "run".into(),
        trajectory_id: "trajectory".into(),
        trace_id: "trace".into(),
    };
    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
    let segments = LayeredSegmentStore::default();
    let invocation = TraceAgentInvocationContext::from_replay_label("run", &trace, 0);
    let error = child
        .dispatcher()
        .open_trace(TraceOpenContext {
            trace: &trace,
            environment: None,
            workspace: None,
            clock: &clock,
            segments: &segments,
            invocation: &invocation,
        })
        .await
        .expect_err("unprovisioned child cannot open a tool sandbox");
    assert!(
        error
            .to_string()
            .contains("requires a provisioned environment")
    );
    assert!(
        child
            .complete_workspace()
            .await
            .expect_err("failed opening cannot publish a candidate")
            .to_string()
            .contains("after tool dispatch failed")
    );
    child.close().await.expect("child closes");
    root.close().await.expect("root closes");
}

#[tokio::test(flavor = "current_thread")]
async fn closed_root_fences_open_shared_dispatch_and_nested_branch_candidates() {
    let root_dispatcher: Rc<dyn ToolDispatcher> = Rc::new(InMemoryToolDispatcher::from_results([
        aiperf_workloads::graph::tools::ToolDispatchResult::completed(
            "before-close",
            0,
            bytes::Bytes::from_static(b"shared result"),
        ),
        aiperf_workloads::graph::tools::ToolDispatchResult::completed(
            "after-child-close",
            0,
            bytes::Bytes::from_static(b"root still works"),
        ),
        aiperf_workloads::graph::tools::ToolDispatchResult::completed(
            "after-close",
            0,
            bytes::Bytes::from_static(b"untouched result"),
        ),
    ]));
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace", root_dispatcher.clone())
        .expect("trace owns one factory");
    let mut root_opening = factory
        .begin_open(&root_request(), None)
        .expect("root begins");
    let mut root = root_opening.open().await.expect("root opens");
    let shared = AgentInvocationRequest {
        identity: AgentInvocationIdentity {
            invocation_id: "trace::shared".into(),
            parent_invocation_id: Some("trace::root".into()),
            ..root_request().identity
        },
        environment: AgentInvocationEnvironment::Shared,
        workspace: AgentInvocationWorkspace::Root,
    };
    let mut shared_opening = factory
        .begin_open(&shared, Some(root.as_ref()))
        .expect("shared child begins");
    let mut shared_child = shared_opening.open().await.expect("shared child opens");
    let cached_dispatcher = shared_child.dispatcher();
    let result = cached_dispatcher
        .dispatch(
            ToolDispatchRequest::new("before-close", "echo before"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("shared child can dispatch while ancestors are open");
    assert_eq!(result.output.as_ref(), b"shared result");
    let trace = TraceIdentity {
        run_id: "run".into(),
        trajectory_id: "trajectory".into(),
        trace_id: "trace".into(),
    };
    let error = cached_dispatcher
        .close_trace(&trace)
        .await
        .expect_err("shared child cannot tear down its parent's backend");
    assert!(error.to_string().contains("cannot close"), "{error}");
    let still_open = root
        .dispatcher()
        .dispatch(
            ToolDispatchRequest::new("after-child-close", "echo root"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("root remains able to execute after child's refused close");
    assert_eq!(still_open.output.as_ref(), b"root still works");

    let grandchild = AgentInvocationRequest {
        identity: AgentInvocationIdentity {
            invocation_id: "trace::grandchild".into(),
            parent_invocation_id: Some("trace::shared".into()),
            ..shared.identity.clone()
        },
        environment: AgentInvocationEnvironment::Isolated,
        workspace: AgentInvocationWorkspace::IsolatedBranch {
            branch_id: "nested".into(),
            candidate_id: "pending".into(),
            parent_invocation_id: "trace::shared".into(),
            parent_snapshot_digest: "blake3:parent-snapshot".into(),
        },
    };
    let mut pending = factory
        .begin_open(&grandchild, Some(shared_child.as_ref()))
        .expect("pending grandchild begins while root is open");
    let mut opened_request = grandchild.clone();
    opened_request.identity.invocation_id = "trace::opened-grandchild".into();
    if let AgentInvocationWorkspace::IsolatedBranch { candidate_id, .. } =
        &mut opened_request.workspace
    {
        *candidate_id = "opened".into();
    }
    let mut opened = factory
        .begin_open(&opened_request, Some(shared_child.as_ref()))
        .expect("second grandchild begins")
        .open()
        .await
        .expect("second grandchild opens");

    root.close().await.expect("root closes before descendants");
    let error = cached_dispatcher
        .dispatch(
            ToolDispatchRequest::new("after-close", "echo forbidden"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect_err("cached shared dispatcher must lose ancestor authority");
    assert!(error.to_string().contains("ancestor closed"), "{error}");
    let untouched = root_dispatcher
        .dispatch(
            ToolDispatchRequest::new("after-close", "echo untouched"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("closed child did not consume the queued command");
    assert_eq!(untouched.output.as_ref(), b"untouched result");
    let error = pending
        .open()
        .await
        .err()
        .expect("pending grandchild is fenced");
    assert!(error.to_string().contains("parent lease closed"), "{error}");
    let error = opened
        .complete_workspace()
        .await
        .expect_err("opened grandchild cannot publish after root close");
    assert!(error.to_string().contains("parent closed"), "{error}");
    let error = factory
        .begin_open(&grandchild, Some(shared_child.as_ref()))
        .err()
        .expect("shared child cannot issue another grandchild after root close");
    assert!(error.to_string().contains("does not own"), "{error}");
    opened.close().await.expect("grandchild closes");
    shared_child.close().await.expect("shared child closes");
}

#[tokio::test(flavor = "current_thread")]
async fn factory_rejects_duplicate_sibling_ids_even_while_openings_are_pending() {
    let factory = InMemoryAgentInvocationLeaseFactoryFactory
        .create("trace", Rc::new(InMemoryToolDispatcher::default()))
        .expect("trace owns one factory");
    let mut root_opening = factory
        .begin_open(&root_request(), None)
        .expect("root begins");
    let mut root = root_opening.open().await.expect("root opens");
    let request = branch_request("choose-a");
    let mut first = factory
        .begin_open(&request, Some(root.as_ref()))
        .expect("first sibling reserves its identity");
    let error = factory
        .begin_open(&request, Some(root.as_ref()))
        .err()
        .expect("duplicate sibling identity is rejected before opening");
    assert!(error.to_string().contains("already issued"), "{error}");
    first.cancel_on_drop();
    let error = factory
        .begin_open(&request, Some(root.as_ref()))
        .err()
        .expect("cancelled identity cannot be reissued");
    assert!(error.to_string().contains("already issued"), "{error}");
    let mut second = factory
        .begin_open(&branch_request("choose-b"), Some(root.as_ref()))
        .expect("distinct sibling identity remains available")
        .open()
        .await
        .expect("distinct sibling opens");
    assert_eq!(
        second
            .complete_workspace()
            .await
            .expect("distinct sibling can finish")
            .expect("isolated sibling mints a candidate")
            .id(),
        "choose-b"
    );
    second.close().await.expect("second closes");
    root.close().await.expect("root closes");
}

/// A child lease may publish only a validated artifact identity. Paths and
/// secret-shaped values are rejected before the candidate can reach a merge
/// receipt, while a factory-minted digest remains opaque.
#[test]
fn workspace_candidate_rejects_untrusted_content_before_receipt_publication() {
    for invalid in ["../../agent-workspace", "api_key=top-secret"] {
        assert!(
            AgentInvocationWorkspaceCandidate::parse("choose-a".into(), invalid).is_err(),
            "candidate parser must reject untrusted content {invalid:?}"
        );
    }

    let candidate = AgentInvocationWorkspaceCandidate::new(
        "choose-a".into(),
        ArtifactDigest::from_bytes(b"frozen-branch-workspace"),
    );
    assert_eq!(candidate.id(), "choose-a");
    assert!(candidate.digest().as_str().starts_with("blake3:"));
}

fn root_request() -> AgentInvocationRequest {
    AgentInvocationRequest {
        identity: AgentInvocationIdentity {
            run_id: "run".into(),
            trajectory_id: "trajectory".into(),
            invocation_id: "trace::root".into(),
            parent_invocation_id: None,
        },
        environment: AgentInvocationEnvironment::Isolated,
        workspace: AgentInvocationWorkspace::Root,
    }
}

fn branch_request(candidate_id: &str) -> AgentInvocationRequest {
    AgentInvocationRequest {
        identity: AgentInvocationIdentity {
            run_id: "run".into(),
            trajectory_id: "trajectory".into(),
            invocation_id: format!("trace::route::{candidate_id}"),
            parent_invocation_id: Some("trace::root".into()),
        },
        environment: AgentInvocationEnvironment::Isolated,
        workspace: AgentInvocationWorkspace::IsolatedBranch {
            branch_id: "route".into(),
            candidate_id: candidate_id.into(),
            parent_invocation_id: "trace::root".into(),
            parent_snapshot_digest: "blake3:parent-snapshot".into(),
        },
    }
}
