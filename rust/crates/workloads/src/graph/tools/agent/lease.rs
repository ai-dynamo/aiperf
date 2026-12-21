// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Invocation leases for deterministic trace-local agent ownership.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::rc::Rc;

use async_trait::async_trait;

use crate::graph::driver::TraceIdentity;
use crate::graph::tools::dispatch::{
    ToolDispatchContext, ToolDispatchError, ToolDispatchRequest, ToolDispatchResult,
    ToolDispatcher, TraceOpenContext,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
/// One trace-local invocation lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvocationLease {
    /// Deterministic per-factory ordinal.
    pub ordinal: u64,
}

/// Factory minting trace-local invocation ownership.
pub trait InvocationLeaseFactory {
    /// Acquire one lease before running an invocation.
    fn acquire(&self) -> InvocationLease;
}

/// Frozen factory creating one worker-local lease factory per trace.
pub trait InvocationLeaseFactoryFactory: Send + Sync {
    /// Create a fresh lease factory for one trace-owned agent loop.
    fn create(
        &self,
        trace_id: &str,
    ) -> Result<Box<dyn InvocationLeaseFactory>, crate::graph::tools::agent::AgentLoopError>;
}

/// Worker-local deterministic lease factory.
#[derive(Default)]
pub struct InMemoryInvocationLeaseFactory {
    next: Cell<u64>,
}

/// Stock factory for trace-local deterministic invocation leases.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemoryInvocationLeaseFactoryFactory;

impl InvocationLeaseFactoryFactory for InMemoryInvocationLeaseFactoryFactory {
    fn create(
        &self,
        _trace_id: &str,
    ) -> Result<Box<dyn InvocationLeaseFactory>, crate::graph::tools::agent::AgentLoopError> {
        Ok(Box::new(InMemoryInvocationLeaseFactory::default()))
    }
}

impl InvocationLeaseFactory for InMemoryInvocationLeaseFactory {
    fn acquire(&self) -> InvocationLease {
        let ordinal = self.next.get();
        self.next.set(ordinal.saturating_add(1));
        InvocationLease { ordinal }
    }
}

/// Identity of one root or delegated agent invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentInvocationIdentity {
    /// Run-wide correlation identity.
    pub run_id: String,
    /// Distinct trajectory-document identity.
    pub trajectory_id: String,
    /// Distinct invocation identity.
    pub invocation_id: String,
    /// Optional parent invocation for a delegated child.
    pub parent_invocation_id: Option<String>,
}

/// Environment ownership selected for a delegated invocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentInvocationEnvironment {
    /// Borrow the parent dispatcher and later sandbox lease.
    Shared,
    /// Ask composition to provision an isolated child environment.
    Isolated,
}

/// Immutable workspace authority selected for one root or branch invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AgentInvocationWorkspace {
    /// The canonical task workspace, owned by the root or borrowed by a
    /// shared delegated invocation.
    Root,
    /// One branch candidate receives an isolated overlay owned by the factory.
    ///
    /// The request deliberately contains no candidate content digest or host
    /// path. The child lease mints that digest only after its workspace reaches
    /// its completion boundary.
    IsolatedBranch {
        /// Declared branch identifier from the immutable control contract.
        branch_id: String,
        /// Deterministic candidate identifier scoped to `branch_id`.
        candidate_id: String,
        /// Parent invocation which owns the source workspace snapshot.
        parent_invocation_id: String,
        /// Immutable source snapshot identity selected before child provisioning.
        parent_snapshot_digest: String,
    },
}

/// Immutable branch-workspace candidate returned only by a completed child lease.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentInvocationWorkspaceCandidate {
    /// Declared candidate identifier selected by the parent merge contract.
    id: String,
    /// Factory-minted immutable content identity for the completed overlay.
    digest: ArtifactDigest,
}

impl AgentInvocationWorkspaceCandidate {
    /// Creates a candidate from a factory-minted validated artifact identity.
    pub fn new(id: String, digest: ArtifactDigest) -> Self {
        Self { id, digest }
    }

    /// Validates a factory-provided textual artifact identity before it may enter
    /// a workspace candidate or a control receipt.
    pub fn parse(
        id: String,
        digest: impl Into<String>,
    ) -> Result<Self, crate::graph::tools::agent::AgentLoopError> {
        let digest = ArtifactDigest::parse(digest).map_err(|_| {
            crate::graph::tools::agent::AgentLoopError::new(
                "workspace candidate digest is not a valid artifact identity",
            )
        })?;
        Ok(Self::new(id, digest))
    }

    /// Borrows the contract-selected candidate identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Borrows the validated immutable workspace content identity.
    pub fn digest(&self) -> &ArtifactDigest {
        &self.digest
    }
}

/// Request passed to lifecycle-owned invocation leasing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AgentInvocationRequest {
    /// Child or root invocation identity.
    pub identity: AgentInvocationIdentity,
    /// Requested parent sharing discipline.
    pub environment: AgentInvocationEnvironment,
    /// Workspace authority requested from the lifecycle-owning factory.
    pub workspace: AgentInvocationWorkspace,
}

/// Terminal child fact retained until the parent joins in authored order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelegatedInvocationTerminal {
    /// Child identity, distinct from its parent and trajectory document.
    pub identity: AgentInvocationIdentity,
    /// Authored deterministic join ordinal.
    pub join_ordinal: usize,
}

/// Sort delegated terminal facts by their authored join order.
pub fn deterministic_delegated_join_order(
    mut terminals: Vec<DelegatedInvocationTerminal>,
) -> Result<Vec<DelegatedInvocationTerminal>, crate::graph::tools::agent::AgentLoopError> {
    terminals.sort_by_key(|terminal| terminal.join_ordinal);
    if terminals
        .windows(2)
        .any(|pair| pair[0].join_ordinal == pair[1].join_ordinal)
    {
        return Err(crate::graph::tools::agent::AgentLoopError::new(
            "delegated invocations have duplicate join ordinals",
        ));
    }
    Ok(terminals)
}

struct InvocationAuthorityState {
    is_closed: Cell<bool>,
    parent: Option<Rc<Self>>,
}

impl InvocationAuthorityState {
    fn is_effectively_closed(&self) -> bool {
        let mut current = Some(self);
        while let Some(authority) = current {
            if authority.is_closed.get() {
                return true;
            }
            current = authority.parent.as_deref();
        }
        false
    }
}

/// Factory-scoped authority retained by an opened invocation lease.
pub struct AgentInvocationLeaseAuthority {
    owner: Rc<()>,
    identity: AgentInvocationIdentity,
    state: Rc<InvocationAuthorityState>,
}

struct InvocationToolDispatcher {
    dispatcher: Rc<dyn ToolDispatcher>,
    authority: Rc<InvocationAuthorityState>,
    authorization: Rc<dyn Fn() -> bool>,
    owns_dispatcher: bool,
}

#[async_trait(?Send)]
impl ToolDispatcher for InvocationToolDispatcher {
    fn backend_identity(&self) -> crate::graph::supplement::TraceBackendIdentity {
        self.dispatcher.backend_identity()
    }

    async fn open_trace(&self, context: TraceOpenContext<'_>) -> Result<(), ToolDispatchError> {
        if !self.owns_dispatcher {
            return Err(ToolDispatchError::new(
                "shared invocation cannot open its parent's dispatcher",
            ));
        }
        if self.authority.is_effectively_closed() {
            return Err(ToolDispatchError::new(
                "invocation lease or ancestor closed",
            ));
        }
        self.dispatcher.open_trace(context).await
    }

    async fn dispatch(
        &self,
        request: ToolDispatchRequest,
        context: &ToolDispatchContext,
    ) -> Result<ToolDispatchResult, ToolDispatchError> {
        if self.authority.is_effectively_closed() {
            return Err(ToolDispatchError::new(
                "invocation lease or ancestor closed",
            ));
        }
        self.dispatcher
            .dispatch(
                request.with_authorization(self.authorization.clone()),
                context,
            )
            .await
    }

    async fn close_trace(&self, trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
        if !self.owns_dispatcher {
            return Err(ToolDispatchError::new(
                "shared invocation cannot close its parent's dispatcher",
            ));
        }
        self.dispatcher.close_trace(trace).await
    }
}

/// Worker-local lease for one agent invocation.
#[async_trait(?Send)]
pub trait AgentInvocationLease {
    /// Borrow the sole dispatcher authorized for this invocation.
    fn dispatcher(&self) -> Rc<dyn ToolDispatcher>;
    /// Return factory-scoped parent authority; unsupported lease types cannot parent stock children.
    fn authority(&self) -> Option<&AgentInvocationLeaseAuthority> {
        None
    }
    /// Synchronously fence resources when an owning task is cancelled or dropped.
    fn close_on_drop(&mut self);
    /// Freeze this child workspace into a merge candidate after successful work.
    ///
    /// Root and shared invocations return `None`; an isolated branch may return
    /// one immutable candidate only while its lease remains open.
    async fn complete_workspace(
        &mut self,
    ) -> Result<Option<AgentInvocationWorkspaceCandidate>, crate::graph::tools::agent::AgentLoopError>
    {
        Ok(None)
    }
    /// Close child resources before the parent or trace ends.
    async fn close(&mut self) -> Result<(), crate::graph::tools::agent::AgentLoopError>;
}

/// Cancellation-safe opening operation that owns provisioned resources until lease transfer.
#[async_trait(?Send)]
pub trait AgentInvocationLeaseOpening {
    /// Finish provisioning and transfer the opened lease to the caller.
    async fn open(
        &mut self,
    ) -> Result<Box<dyn AgentInvocationLease>, crate::graph::tools::agent::AgentLoopError>;
    /// Synchronously fence provisioned resources if opening is cancelled or dropped.
    fn cancel_on_drop(&mut self);
}

/// Lifecycle-owned factory for root and delegated invocation leases.
pub trait AgentInvocationLeaseFactory {
    /// Begin one fresh root or child lease with cancellation-safe resource ownership.
    fn begin_open(
        &self,
        request: &AgentInvocationRequest,
        parent: Option<&dyn AgentInvocationLease>,
    ) -> Result<Box<dyn AgentInvocationLeaseOpening>, crate::graph::tools::agent::AgentLoopError>;
}

struct InMemoryAgentInvocationLeaseOpening {
    lease: Option<Box<dyn AgentInvocationLease>>,
    parent_authority: Option<Rc<InvocationAuthorityState>>,
}

#[async_trait(?Send)]
impl AgentInvocationLeaseOpening for InMemoryAgentInvocationLeaseOpening {
    async fn open(
        &mut self,
    ) -> Result<Box<dyn AgentInvocationLease>, crate::graph::tools::agent::AgentLoopError> {
        let mut lease = self.lease.take().ok_or_else(|| {
            crate::graph::tools::agent::AgentLoopError::new(
                "invocation lease opening was already consumed",
            )
        })?;
        if self
            .parent_authority
            .as_ref()
            .is_some_and(|authority| authority.is_effectively_closed())
        {
            lease.close_on_drop();
            return Err(crate::graph::tools::agent::AgentLoopError::new(
                "parent lease closed before child opening completed",
            ));
        }
        Ok(lease)
    }

    fn cancel_on_drop(&mut self) {
        if let Some(mut lease) = self.lease.take() {
            lease.close_on_drop();
        }
    }
}

/// Frozen factory creating one lifecycle owner for every trace-owned agent loop.
pub trait AgentInvocationLeaseFactoryFactory: Send + Sync {
    /// Create one lifecycle owner and transfer its root dispatcher ownership.
    fn create(
        &self,
        trace_id: &str,
        root_dispatcher: Rc<dyn ToolDispatcher>,
    ) -> Result<Box<dyn AgentInvocationLeaseFactory>, crate::graph::tools::agent::AgentLoopError>;
}

/// Stock factory for deterministic trace-local lifecycle owners.
#[derive(Clone, Copy, Debug, Default)]
pub struct InMemoryAgentInvocationLeaseFactoryFactory;

impl AgentInvocationLeaseFactoryFactory for InMemoryAgentInvocationLeaseFactoryFactory {
    fn create(
        &self,
        _trace_id: &str,
        root_dispatcher: Rc<dyn ToolDispatcher>,
    ) -> Result<Box<dyn AgentInvocationLeaseFactory>, crate::graph::tools::agent::AgentLoopError>
    {
        Ok(Box::new(
            InMemoryAgentInvocationLeaseFactory::with_root_dispatcher(root_dispatcher),
        ))
    }
}

/// Trace-local lease with an authority-checked dispatcher and workspace boundary.
pub struct InMemoryAgentInvocationLease {
    dispatcher: Rc<dyn ToolDispatcher>,
    authority: AgentInvocationLeaseAuthority,
    unprovisioned_child: Option<Rc<UnprovisionedIsolatedToolDispatcher>>,
    workspace: AgentInvocationWorkspace,
}

impl Drop for InMemoryAgentInvocationLease {
    fn drop(&mut self) {
        self.authority.state.is_closed.set(true);
    }
}

#[async_trait(?Send)]
impl AgentInvocationLease for InMemoryAgentInvocationLease {
    fn dispatcher(&self) -> Rc<dyn ToolDispatcher> {
        self.dispatcher.clone()
    }

    fn authority(&self) -> Option<&AgentInvocationLeaseAuthority> {
        Some(&self.authority)
    }

    fn close_on_drop(&mut self) {
        self.authority.state.is_closed.set(true);
    }

    async fn complete_workspace(
        &mut self,
    ) -> Result<Option<AgentInvocationWorkspaceCandidate>, crate::graph::tools::agent::AgentLoopError>
    {
        if self.authority.state.is_effectively_closed() {
            return Err(crate::graph::tools::agent::AgentLoopError::new(
                "cannot complete a workspace after its invocation or parent closed",
            ));
        }
        if self
            .unprovisioned_child
            .as_ref()
            .is_some_and(|dispatcher| dispatcher.has_failed.get())
        {
            return Err(crate::graph::tools::agent::AgentLoopError::new(
                "cannot complete an isolated workspace after tool dispatch failed",
            ));
        }
        let AgentInvocationWorkspace::IsolatedBranch {
            branch_id,
            candidate_id,
            parent_invocation_id,
            parent_snapshot_digest,
        } = &self.workspace
        else {
            return Ok(None);
        };
        let material = format!(
            "native-graph-workspace-candidate-v1\x1f{branch_id}\x1f{candidate_id}\x1f{parent_invocation_id}\x1f{parent_snapshot_digest}"
        );
        Ok(Some(AgentInvocationWorkspaceCandidate::new(
            candidate_id.clone(),
            ArtifactDigest::from_bytes(material.as_bytes()),
        )))
    }

    async fn close(&mut self) -> Result<(), crate::graph::tools::agent::AgentLoopError> {
        self.close_on_drop();
        Ok(())
    }
}

struct UnprovisionedIsolatedToolDispatcher {
    has_failed: Cell<bool>,
}

#[async_trait(?Send)]
impl ToolDispatcher for UnprovisionedIsolatedToolDispatcher {
    async fn open_trace(&self, _context: TraceOpenContext<'_>) -> Result<(), ToolDispatchError> {
        self.has_failed.set(true);
        Err(ToolDispatchError::new(
            "isolated child tool dispatch requires a provisioned environment",
        ))
    }

    async fn dispatch(
        &self,
        _request: ToolDispatchRequest,
        _context: &ToolDispatchContext,
    ) -> Result<ToolDispatchResult, ToolDispatchError> {
        self.has_failed.set(true);
        Err(ToolDispatchError::new(
            "isolated child tool dispatch requires a provisioned environment",
        ))
    }

    async fn close_trace(&self, _trace: &TraceIdentity) -> Result<(), ToolDispatchError> {
        Ok(())
    }
}

/// Deterministic lifecycle owner used by recorded replay and driver contract tests.
pub struct InMemoryAgentInvocationLeaseFactory {
    owner: Rc<()>,
    root_dispatcher: RefCell<Option<Rc<dyn ToolDispatcher>>>,
    issued_invocation_ids: RefCell<HashSet<String>>,
}

impl InMemoryAgentInvocationLeaseFactory {
    /// Construct a per-trace lifecycle owner for an already-created root dispatcher.
    pub fn with_root_dispatcher(root_dispatcher: Rc<dyn ToolDispatcher>) -> Self {
        Self {
            owner: Rc::new(()),
            root_dispatcher: RefCell::new(Some(root_dispatcher)),
            issued_invocation_ids: RefCell::new(HashSet::new()),
        }
    }
}

impl AgentInvocationLeaseFactory for InMemoryAgentInvocationLeaseFactory {
    fn begin_open(
        &self,
        request: &AgentInvocationRequest,
        parent: Option<&dyn AgentInvocationLease>,
    ) -> Result<Box<dyn AgentInvocationLeaseOpening>, crate::graph::tools::agent::AgentLoopError>
    {
        validate_workspace_request(request)?;
        let parent = match (request.identity.parent_invocation_id.as_deref(), parent) {
            (None, None) => None,
            (None, Some(_)) => {
                return Err(crate::graph::tools::agent::AgentLoopError::new(
                    "root invocation cannot borrow a parent lease",
                ));
            }
            (Some(_), None) => {
                return Err(crate::graph::tools::agent::AgentLoopError::new(
                    "delegated invocation requires a parent lease",
                ));
            }
            (Some(expected), Some(parent)) => {
                let authority = parent.authority().ok_or_else(|| {
                    crate::graph::tools::agent::AgentLoopError::new(
                        "parent lease has no factory authority",
                    )
                })?;
                if !Rc::ptr_eq(&self.owner, &authority.owner)
                    || authority.state.is_effectively_closed()
                    || authority.identity.invocation_id != expected
                    || request.identity.invocation_id == expected
                    || authority.identity.run_id != request.identity.run_id
                {
                    return Err(crate::graph::tools::agent::AgentLoopError::new(
                        "parent lease does not own this delegated invocation",
                    ));
                }
                Some(parent)
            }
        };
        let parent_authority = parent
            .and_then(|lease| lease.authority())
            .map(|authority| authority.state.clone());
        if self
            .issued_invocation_ids
            .borrow()
            .contains(&request.identity.invocation_id)
        {
            return Err(crate::graph::tools::agent::AgentLoopError::new(
                "invocation ID was already issued by this factory",
            ));
        }
        let (dispatcher, unprovisioned_child): (
            Rc<dyn ToolDispatcher>,
            Option<Rc<UnprovisionedIsolatedToolDispatcher>>,
        ) = match &request.workspace {
            AgentInvocationWorkspace::Root if request.identity.parent_invocation_id.is_none() => {
                let dispatcher = self.root_dispatcher.borrow_mut().take().ok_or_else(|| {
                    crate::graph::tools::agent::AgentLoopError::new(
                        "root invocation dispatcher is missing or already claimed",
                    )
                })?;
                (dispatcher, None)
            }
            AgentInvocationWorkspace::Root => {
                let dispatcher = parent
                    .ok_or_else(|| {
                        crate::graph::tools::agent::AgentLoopError::new(
                            "shared delegated invocation requires a parent lease",
                        )
                    })?
                    .dispatcher();
                (dispatcher, None)
            }
            AgentInvocationWorkspace::IsolatedBranch { .. } => {
                let child = Rc::new(UnprovisionedIsolatedToolDispatcher {
                    has_failed: Cell::new(false),
                });
                (child.clone(), Some(child))
            }
        };
        self.issued_invocation_ids
            .borrow_mut()
            .insert(request.identity.invocation_id.clone());
        let state = Rc::new(InvocationAuthorityState {
            is_closed: Cell::new(false),
            parent: parent_authority.clone(),
        });
        let dispatch_authority = state.clone();
        Ok(Box::new(InMemoryAgentInvocationLeaseOpening {
            parent_authority,
            lease: Some(Box::new(InMemoryAgentInvocationLease {
                dispatcher: Rc::new(InvocationToolDispatcher {
                    dispatcher,
                    authority: state.clone(),
                    authorization: Rc::new(move || !dispatch_authority.is_effectively_closed()),
                    owns_dispatcher: request.environment == AgentInvocationEnvironment::Isolated,
                }),
                authority: AgentInvocationLeaseAuthority {
                    owner: self.owner.clone(),
                    identity: request.identity.clone(),
                    state,
                },
                unprovisioned_child,
                workspace: request.workspace.clone(),
            })),
        }))
    }
}

fn validate_workspace_request(
    request: &AgentInvocationRequest,
) -> Result<(), crate::graph::tools::agent::AgentLoopError> {
    match &request.workspace {
        AgentInvocationWorkspace::Root
            if request.identity.parent_invocation_id.is_none()
                && request.environment == AgentInvocationEnvironment::Isolated =>
        {
            Ok(())
        }
        AgentInvocationWorkspace::Root
            if request.identity.parent_invocation_id.is_some()
                && request.environment == AgentInvocationEnvironment::Shared =>
        {
            Ok(())
        }
        AgentInvocationWorkspace::Root => Err(crate::graph::tools::agent::AgentLoopError::new(
            "root workspace must be owned by an isolated root or borrowed by a shared child",
        )),
        AgentInvocationWorkspace::IsolatedBranch {
            branch_id,
            candidate_id,
            parent_invocation_id,
            parent_snapshot_digest,
        } => {
            if request.environment != AgentInvocationEnvironment::Isolated
                || branch_id.is_empty()
                || candidate_id.is_empty()
                || parent_invocation_id.is_empty()
                || parent_snapshot_digest.is_empty()
                || request.identity.parent_invocation_id.as_deref() != Some(parent_invocation_id)
            {
                return Err(crate::graph::tools::agent::AgentLoopError::new(
                    "isolated branch workspace request does not match its parent invocation authority",
                ));
            }
            Ok(())
        }
    }
}
