// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Append-only cross-chunk agent and graph session state.
//!
//! Nodes and edges arrive out of order and across arbitrary partition
//! boundaries. State is append-only: a node identity is never rewritten, an
//! edge is never removed, and a declared-but-unseen predecessor is retained
//! rather than resolved optimistically. Readiness is incremental — each edge
//! insertion contributes exactly one pending count and each terminal decrements
//! exactly one — so a chunk costs work proportional to the fragments it carries,
//! not to the graph accumulated so far.
//!
//! Two refusals keep the structure safe. An edge that would close a cycle is
//! refused at ingest, because the graph is append-only and every prior insertion
//! left it acyclic. An edge naming a target that already released or terminated
//! is refused for the same reason: it would retroactively change a dependency
//! the action host has already acted on.
//!
//! Recorded agent events are retained as *inert* nodes. They participate in
//! readiness and reach terminal, but never dispatch — the streaming analogue of
//! `ExecutableGraphNode::static_request_count()` returning zero for a recorded
//! tool. Modelling inertness as "drop the node" would break predecessor
//! counting; modelling it as "never terminal" would deadlock the graph.

use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, VecDeque},
    rc::Rc,
};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use smallvec::SmallVec;

use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::ProgramId;

use crate::streaming::{
    action::{ActionExecutionEvent, DatasetActionSchema, canonical_action_schema},
    budget::{BudgetError, BudgetLease, StreamingResourceBudget},
    eviction::RetainedProgramFrontier,
    failure::SessionFailureCode,
    format::{SessionWatermark, StreamingFormatDescriptor},
    identity::{
        ContentDigest, DuplicateDisposition, GlobalSequence, LogicalRecordReceipt,
        SessionCausalFrontier, StableActionId, StableOrderKey, StableRecordId, StableSessionKey,
        classify_logical_duplicate, stable_action_id_from_causes, stable_record_id_from_key,
    },
    session::{
        DatasetActionSink, SessionClosureCapability, SessionCoordinatorError, SessionPlacement,
        SessionSealReceipt, SessionStateRetention, StreamingSessionCoordinator,
        StreamingSessionPrepareContext, StreamingSessionProgramDescriptor,
        StreamingSessionProgramFactory, ValidatedStreamingSessionProgramConfig,
    },
    source::SourceSeal,
    unit::{
        ActionContentLeaseSet, DatasetActionKind, DatasetActionV1, EventTimeUtc,
        ExecutableDatasetAction, SessionFragmentLease, SessionGraphAction, SessionMutationV1,
        SessionTerminalAction, SourcePosition, StateBudgetFailureCode, StreamingSessionFragment,
        UnitProvenance,
    },
};
use aiperf_core::model::exchange::catalog::WorkloadDescriptor;

/// Stable registry identity of this session program.
pub const AGENT_GRAPH_PROGRAM_ID: &str = "agent_graph";

/// Canonical fragment schema this program joins.
pub const AGENT_GRAPH_FRAGMENT_SCHEMA: &str = "aiperf.stream.session-fragment.v1";

/// Immutable registry metadata for the incremental agent/graph program.
///
/// The program can emit both a graph-node action and a terminal action, so both
/// schemas are declared: the action host validates exactly one prepared binding
/// per emitted schema, and an undeclared schema surfaces as a run-time
/// capability-agreement failure rather than a design decision.
pub static AGENT_GRAPH_SESSION_PROGRAM: StreamingSessionProgramDescriptor =
    StreamingSessionProgramDescriptor {
        id: AGENT_GRAPH_PROGRAM_ID,
        description: "Append-only cross-chunk agent and graph session state",
        fragment_input_schemas: &[AGENT_GRAPH_FRAGMENT_SCHEMA],
        action_schemas: &[
            "aiperf.action.graph_node.v1",
            "aiperf.action.session_terminal.v1",
        ],
        // Partition exhaustion is a decoder event, not a closure proof: this
        // program closes only on an authored close or a proven finite seal.
        closure: &[
            SessionClosureCapability::ExplicitClose,
            SessionClosureCapability::FiniteSeal,
        ],
        // Spill authority belongs to a separate owner; until it exists this
        // program proves its bound in memory and refuses beyond it.
        retention: SessionStateRetention::BoundedMemory,
        placement: SessionPlacement::RoutedByStableSession,
        supports_virtual_clock: true,
    };

/// Return the exact action schemas an `agent_graph` run can emit.
///
/// The action host binds exactly one prepared binding per emitted schema, so
/// this is the set a run plan must cover before the host is constructed.
#[must_use]
pub fn agent_graph_emitted_action_schemas() -> BTreeSet<DatasetActionSchema> {
    [
        canonical_action_schema(DatasetActionKind::GraphNode),
        canonical_action_schema(DatasetActionKind::SessionTerminal),
    ]
    .into_iter()
    .collect()
}

/// Whether a node dispatches or is inert recorded state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphNodeRole {
    /// Dispatches one graph-node action.
    Llm,
    /// Recorded tool or agent event; never executed.
    InertRecorded,
}

/// Append-only node lifecycle. Transitions are strictly forward.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GraphNodeState {
    /// Declared, with at least one declared predecessor still outstanding.
    Waiting,
    /// Every declared predecessor is terminal; the action has been emitted.
    Released,
    /// The node reached a terminal receipt, or is inert and never dispatches.
    Terminal,
}

/// One append-only graph node.
///
/// `pending_predecessors` counts declared predecessors that have not yet
/// reached terminal. It is the whole readiness mechanism: an edge insertion
/// contributes one, a terminal removes exactly one, and zero means "release".
#[derive(Debug)]
struct GraphSessionNode {
    node_key: String,
    /// Leaf handle in the layered segment store for this node's request body.
    request_handle: ProgramId,
    role: GraphNodeRole,
    pending_predecessors: usize,
    state: GraphNodeState,
    action_id: Option<StableActionId>,
    // Retained separately from the node so a growing graph charges
    // incrementally rather than reallocating one lease per session.
    #[allow(dead_code)]
    lease: BudgetLease,
}

/// One session's complete append-only graph.
#[derive(Debug)]
pub struct GraphSessionScope {
    session_key: StableSessionKey,
    nodes: BTreeMap<StableRecordId, GraphSessionNode>,
    /// Complete append-only adjacency, including edges whose endpoints are
    /// still undeclared. Successor lookup is therefore total.
    edges: BTreeMap<StableRecordId, SmallVec<[StableRecordId; 2]>>,
    /// Inbound edges naming a `to` node that has not been declared yet.
    ///
    /// Each entry is removed the moment its target node is declared, so this is
    /// a transient hidden-parent buffer, never a second copy of the graph.
    orphan_edges: BTreeMap<StableRecordId, SmallVec<[StableRecordId; 2]>>,
    receipts: BTreeMap<StableRecordId, LogicalRecordReceipt>,
    ready: VecDeque<StableRecordId>,
    causal_ordinal: u64,
    pending_close_reason: Option<String>,
    is_terminal_emitted: bool,
    last_action: Option<StableActionId>,
    last_provenance: UnitProvenance,
    last_stable_order: StableOrderKey,
    last_source_position: SourcePosition,
    first_source_position: SourcePosition,
    last_event_time: Option<EventTimeUtc>,
    version: u64,
}

impl GraphSessionScope {
    fn new(session_key: StableSessionKey, fragment: &StreamingSessionFragment) -> Self {
        Self {
            session_key,
            nodes: BTreeMap::new(),
            edges: BTreeMap::new(),
            orphan_edges: BTreeMap::new(),
            receipts: BTreeMap::new(),
            ready: VecDeque::new(),
            causal_ordinal: 0,
            pending_close_reason: None,
            is_terminal_emitted: false,
            last_action: None,
            last_provenance: fragment.provenance.clone(),
            last_stable_order: fragment.stable_tie_break,
            last_source_position: fragment.source_position,
            first_source_position: fragment.source_position,
            last_event_time: fragment.event_time,
            version: 0,
        }
    }

    /// Return the stable session key joining fragments across partitions.
    #[must_use]
    pub const fn session_key(&self) -> StableSessionKey {
        self.session_key
    }

    /// Return the number of declared nodes.
    #[must_use]
    #[cfg(any(test, feature = "test-util"))]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Return the number of inbound edges parked on undeclared targets.
    #[must_use]
    pub fn orphan_edge_count(&self) -> usize {
        self.orphan_edges.values().map(SmallVec::len).sum()
    }

    /// Derive the stable record identity of one producer node key.
    ///
    /// The session key is the namespace, so two producers in different input
    /// domains cannot collide on an identical authored key.
    #[must_use]
    pub fn node_record_id(&self, node_key: &str) -> StableRecordId {
        stable_record_id_from_key(self.session_key.as_bytes(), node_key.as_bytes())
    }

    /// Drain the released-but-unemitted node keys in release order.
    #[must_use]
    pub fn take_ready(&mut self) -> Vec<String> {
        let drained: Vec<StableRecordId> = self.ready.drain(..).collect();
        drained
            .into_iter()
            .filter_map(|record_id| self.nodes.get(&record_id).map(|node| node.node_key.clone()))
            .collect()
    }

    /// Whether every declared node has reached terminal.
    #[must_use]
    fn is_quiescent(&self) -> bool {
        self.nodes
            .values()
            .all(|node| matches!(node.state, GraphNodeState::Terminal))
    }

    /// Whether `target` is reachable from `start` over declared adjacency.
    ///
    /// The search terminates at the first witness and visits each node at most
    /// once, so it is bounded by the session's retained node budget.
    fn is_reachable(&self, start: StableRecordId, target: StableRecordId) -> bool {
        if start == target {
            return true;
        }
        let mut seen = BTreeSet::new();
        let mut frontier = vec![start];
        seen.insert(start);
        while let Some(current) = frontier.pop() {
            let Some(successors) = self.edges.get(&current) else {
                continue;
            };
            for successor in successors {
                if *successor == target {
                    return true;
                }
                if seen.insert(*successor) {
                    frontier.push(*successor);
                }
            }
        }
        false
    }

    /// Insert one edge, refusing a cycle or a post-execution dependency.
    ///
    /// Because the graph is append-only and every prior insertion left it
    /// acyclic, `from -> to` closes a cycle if and only if `from` is already
    /// reachable from `to`. Both refusals happen before any mutation, so a
    /// refused edge leaves the graph byte-identical.
    fn insert_edge(
        &mut self,
        from: StableRecordId,
        to: StableRecordId,
    ) -> Result<(), SessionCoordinatorError> {
        if self.is_reachable(to, from) {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::GraphCycle,
            ));
        }
        // An edge into a node the host already acted on would retroactively
        // change a dependency; refuse rather than emit a second, differently
        // caused action for one identity.
        if matches!(
            self.nodes.get(&to).map(|node| node.state),
            Some(GraphNodeState::Released | GraphNodeState::Terminal)
        ) {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::EdgeAfterExecution,
            ));
        }
        let successors = self.edges.entry(from).or_default();
        if successors.contains(&to) {
            // An identical redeclared edge is idempotent, not a second
            // dependency: counting it twice would strand the target forever.
            return Ok(());
        }
        successors.push(to);

        // The terminal probe needs a shared borrow of the node map, so the
        // target's presence is resolved before any mutable borrow is taken.
        if self.nodes.contains_key(&to) {
            let is_source_terminal = matches!(
                self.nodes.get(&from).map(|source| source.state),
                Some(GraphNodeState::Terminal)
            );
            if !is_source_terminal && let Some(node) = self.nodes.get_mut(&to) {
                node.pending_predecessors = node.pending_predecessors.saturating_add(1);
            }
        } else {
            // Retain the hidden predecessor so declaration can initialize the
            // target's pending count instead of releasing it optimistically.
            self.orphan_edges.entry(to).or_default().push(from);
        }
        self.version = self.version.saturating_add(1);
        Ok(())
    }

    /// Declare one node and release it when it is already causally ready.
    ///
    /// Returns `true` when the node was newly declared; a redeclaration is a
    /// no-op (`false`) so the caller does not pin its program root twice.
    fn declare_node(
        &mut self,
        record_id: StableRecordId,
        node_key: String,
        request_handle: ProgramId,
        role: GraphNodeRole,
        lease: BudgetLease,
    ) -> Result<bool, SessionCoordinatorError> {
        if self.nodes.contains_key(&record_id) {
            // Identity is immutable: a redeclaration is classified by the
            // coordinator's receipt map before it reaches here.
            return Ok(false);
        }
        // Inbound edges parked while this node was hidden resolve here, and a
        // predecessor that is already terminal never contributes a count.
        let parked = self.orphan_edges.remove(&record_id).unwrap_or_default();
        let pending = parked
            .iter()
            .filter(|from| {
                !matches!(
                    self.nodes.get(*from).map(|node| node.state),
                    Some(GraphNodeState::Terminal)
                )
            })
            .count();
        self.nodes.insert(
            record_id,
            GraphSessionNode {
                node_key,
                request_handle,
                role,
                pending_predecessors: pending,
                state: GraphNodeState::Waiting,
                action_id: None,
                lease,
            },
        );
        self.version = self.version.saturating_add(1);
        self.settle(record_id);
        Ok(true)
    }

    /// Record one terminal and release every successor that became ready.
    fn mark_terminal(&mut self, record_id: StableRecordId) {
        let mut worklist = vec![record_id];
        while let Some(current) = worklist.pop() {
            match self.nodes.get_mut(&current) {
                Some(node) if !matches!(node.state, GraphNodeState::Terminal) => {
                    node.state = GraphNodeState::Terminal;
                }
                // A repeated terminal for one logical identity — a retried
                // trial, or a replayed receipt — is absorbed, not counted
                // twice.
                _ => continue,
            }
            self.version = self.version.saturating_add(1);
            let Some(successors) = self.edges.get(&current).cloned() else {
                continue;
            };
            for successor in successors {
                let Some(node) = self.nodes.get_mut(&successor) else {
                    continue;
                };
                node.pending_predecessors = node.pending_predecessors.saturating_sub(1);
                if let Some(cascaded) = self.settle_returning_inert(successor) {
                    worklist.push(cascaded);
                }
            }
        }
    }

    /// Release a node whose declared predecessors are all terminal.
    fn settle(&mut self, record_id: StableRecordId) {
        if let Some(cascaded) = self.settle_returning_inert(record_id) {
            self.mark_terminal(cascaded);
        }
    }

    /// Release `record_id` when ready, returning it when it is inert.
    ///
    /// An inert node reaches terminal instead of dispatching, so its own
    /// terminal must cascade. Returning it rather than recursing keeps the
    /// cascade on the caller's explicit worklist.
    fn settle_returning_inert(&mut self, record_id: StableRecordId) -> Option<StableRecordId> {
        let node = self.nodes.get_mut(&record_id)?;
        if !matches!(node.state, GraphNodeState::Waiting) || node.pending_predecessors != 0 {
            return None;
        }
        match node.role {
            GraphNodeRole::InertRecorded => Some(record_id),
            GraphNodeRole::Llm => {
                node.state = GraphNodeState::Released;
                self.ready.push_back(record_id);
                None
            }
        }
    }
}

/// Validated startup-only configuration for the `agent_graph` program.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentGraphProgramConfig {
    /// Maximum simultaneously live graph sessions.
    #[serde(default = "default_max_active_sessions")]
    pub max_active_sessions: usize,
    /// Maximum declared nodes retained for one session.
    #[serde(default = "default_max_nodes_per_session")]
    pub max_nodes_per_session: usize,
    /// Maximum inbound edges parked on undeclared targets for one session.
    #[serde(default = "default_max_orphan_edges")]
    pub max_orphan_edges_per_session: usize,
    /// Maximum retained authored request bytes for one session.
    #[serde(default = "default_max_request_bytes")]
    pub max_request_bytes_per_session: usize,
}

const fn default_max_active_sessions() -> usize {
    4096
}

const fn default_max_nodes_per_session() -> usize {
    4096
}

const fn default_max_orphan_edges() -> usize {
    4096
}

const fn default_max_request_bytes() -> usize {
    1 << 22
}

impl Default for AgentGraphProgramConfig {
    fn default() -> Self {
        Self {
            max_active_sessions: default_max_active_sessions(),
            max_nodes_per_session: default_max_nodes_per_session(),
            max_orphan_edges_per_session: default_max_orphan_edges(),
            max_request_bytes_per_session: default_max_request_bytes(),
        }
    }
}

impl AgentGraphProgramConfig {
    fn validate_limits(self) -> Result<Self, SessionCoordinatorError> {
        if self.max_active_sessions == 0
            || self.max_nodes_per_session == 0
            || self.max_orphan_edges_per_session == 0
            || self.max_request_bytes_per_session == 0
        {
            // A zero bound is an unbounded causality state with extra steps.
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnboundedCausalityState,
            ));
        }
        Ok(self)
    }
}

/// Startup factory for the `agent_graph` session program.
#[derive(Clone, Copy, Debug, Default)]
pub struct StreamingAgentGraphProgramFactory;

impl StreamingSessionProgramFactory for StreamingAgentGraphProgramFactory {
    fn descriptor(&self) -> &'static StreamingSessionProgramDescriptor {
        &AGENT_GRAPH_SESSION_PROGRAM
    }

    fn validate(
        &self,
        authored: &RawValue,
        format: &StreamingFormatDescriptor,
        _workload: &WorkloadDescriptor,
    ) -> Result<Box<dyn ValidatedStreamingSessionProgramConfig>, SessionCoordinatorError> {
        if !AGENT_GRAPH_SESSION_PROGRAM
            .fragment_input_schemas
            .contains(&format.output_schema)
        {
            return Err(SessionCoordinatorError::session(
                SessionFailureCode::UnsupportedMutation,
            ));
        }
        let config: AgentGraphProgramConfig =
            serde_json::from_str(authored.get()).map_err(|_| {
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
        Ok(Box::new(config.validate_limits()?))
    }

    fn prepare(
        &self,
        config: Box<dyn ValidatedStreamingSessionProgramConfig>,
        context: &StreamingSessionPrepareContext,
    ) -> Result<Box<dyn StreamingSessionCoordinator>, SessionCoordinatorError> {
        // The erased value must be reached through an explicit reborrow:
        // `config.as_any()` would erase the box rather than the value.
        let config = *ValidatedStreamingSessionProgramConfig::as_any(config.as_ref())
            .downcast_ref::<AgentGraphProgramConfig>()
            .ok_or_else(|| {
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation)
            })?;
        Ok(Box::new(StreamingAgentGraphCoordinator::new(
            config, context,
        )))
    }
}

#[linkme::distributed_slice(crate::streaming::declaration::STREAMING_SESSION_PROGRAM_REGISTRATIONS)]
static AGENT_GRAPH_SESSION_PROGRAM_DECLARATION:
    crate::streaming::declaration::StreamingSessionProgramRegistration =
    crate::streaming::declaration::StreamingSessionProgramRegistration {
        bundle_type_id:
            crate::streaming::declaration::builtin_streaming_session_programs_bundle_type_id,
        origin: crate::streaming::declaration::DeclarationOrigin {
            module: module_path!(),
            line: line!(),
            column: column!(),
            implementation: stringify!(StreamingAgentGraphProgramFactory),
        },
        id: "agent_graph",
        factory: || {
            ::std::sync::Arc::new(StreamingAgentGraphProgramFactory)
                as ::std::sync::Arc<dyn crate::streaming::session::StreamingSessionProgramFactory>
        },
    };

/// Run-scoped owner of every live `agent_graph` session.
#[derive(Debug)]
pub struct StreamingAgentGraphCoordinator {
    program_semantic_digest: ContentDigest,
    stream_identity: ContentDigest,
    limits: AgentGraphProgramConfig,
    state_budget: StreamingResourceBudget,
    sessions: BTreeMap<StableSessionKey, GraphSessionScope>,
    in_flight: BTreeMap<StableActionId, (StableSessionKey, StableRecordId)>,
    causal_frontier: SessionCausalFrontier,
    /// Whether a digest input moved since `causal_frontier` was derived.
    ///
    /// The frontier digest folds the global sequence, every live session's
    /// version, and the latest event time. Publishing is unconditional (the
    /// sink always observes the current proof), but re-deriving is skipped
    /// while none of those inputs has moved, so a drain that emits nothing
    /// does not re-hash every live session.
    frontier_stale: bool,
    next_global_sequence: u64,
    latest_event_time: Option<EventTimeUtc>,
    /// Shared layered segment builder. Request bodies are interned as
    /// parentless raw content and a static transcript program at declaration.
    builder: Rc<RefCell<LayeredSegmentBuilder>>,
    programs: Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    /// Incremental frontier over every declared node's request root; a root
    /// is priced once against the arena and pinned for the run (graph state
    /// is append-only, so nodes are never released).
    retained_frontier: RetainedProgramFrontier,
}

impl StreamingAgentGraphCoordinator {
    /// Construct one run-scoped coordinator from a validated configuration.
    #[must_use]
    pub fn new(config: AgentGraphProgramConfig, context: &StreamingSessionPrepareContext) -> Self {
        Self {
            program_semantic_digest: context.program_semantic_digest,
            stream_identity: context.stream_semantic_digest,
            limits: config,
            state_budget: context.session_state_budget.clone(),
            sessions: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            causal_frontier: SessionCausalFrontier {
                through_sequence: GlobalSequence::new(0),
                event_time: None,
                digest: ContentDigest::from_bytes([0; 32]),
            },
            next_global_sequence: 0,
            latest_event_time: None,
            frontier_stale: true,
            builder: context.builder.clone(),
            programs: context.programs.clone(),
            retained_frontier: RetainedProgramFrontier::default(),
        }
    }

    /// Borrow one session's append-only graph.
    #[must_use]
    #[cfg(any(test, feature = "test-util"))]
    pub fn scope(&self, session_key: StableSessionKey) -> Option<&GraphSessionScope> {
        self.sessions.get(&session_key)
    }

    async fn ingest_mutation(
        &mut self,
        mut fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let session_key = fragment.session_key;
        // Vocabulary acceptance precedes every state change, so an unaccepted
        // mutation never opens a session.
        let accepted = AcceptedGraphMutation::classify(&mut fragment.mutation)?;
        let receipt = LogicalRecordReceipt {
            record_id: fragment.record_id,
            content_digest: accepted.canonical_content_digest(),
            provenance: fragment.provenance.clone(),
        };

        if let Some(scope) = self.sessions.get(&session_key)
            && let Some(existing) = scope.receipts.get(&fragment.record_id)
        {
            let disposition = classify_logical_duplicate(existing, &receipt).map_err(|_| {
                SessionCoordinatorError::session(SessionFailureCode::ConflictingMutation)
            })?;
            if matches!(disposition, DuplicateDisposition::Identical) {
                // Idempotent replay: dropping the fragment returns its charge.
                return Ok(());
            }
        }

        self.admit_session(session_key, &fragment)?;
        self.incorporate(session_key, &fragment, accepted, receipt)?;
        drop(fragment.lease);
        self.drain_ready(session_key, output).await
    }

    fn admit_session(
        &mut self,
        session_key: StableSessionKey,
        fragment: &StreamingSessionFragment,
    ) -> Result<(), SessionCoordinatorError> {
        if self.sessions.contains_key(&session_key) {
            return Ok(());
        }
        if self.sessions.len() >= self.limits.max_active_sessions {
            return Err(SessionCoordinatorError::state_budget(
                StateBudgetFailureCode::ItemCapacity,
            ));
        }
        self.sessions
            .insert(session_key, GraphSessionScope::new(session_key, fragment));
        // A new session contributes its key and version to the frontier digest.
        self.frontier_stale = true;
        Ok(())
    }

    fn incorporate(
        &mut self,
        session_key: StableSessionKey,
        fragment: &StreamingSessionFragment,
        accepted: AcceptedGraphMutation,
        receipt: LogicalRecordReceipt,
    ) -> Result<(), SessionCoordinatorError> {
        match accepted {
            AcceptedGraphMutation::Node {
                node_key,
                request,
                role,
            } => {
                self.declare_node(session_key, node_key, request, role)?;
            }
            AcceptedGraphMutation::Edge { from, to } => {
                // Read the authored bound before borrowing the session scope:
                // the limits live on `self`, which `session_mut` borrows.
                let max_orphan_edges = self.limits.max_orphan_edges_per_session;
                let scope = self.session_mut(session_key)?;
                let from_id = scope.node_record_id(&from);
                let to_id = scope.node_record_id(&to);
                let is_redeclared = scope
                    .edges
                    .get(&from_id)
                    .is_some_and(|successors| successors.contains(&to_id));
                if !scope.nodes.contains_key(&to_id)
                    && !is_redeclared
                    && scope.orphan_edge_count() >= max_orphan_edges
                {
                    return Err(SessionCoordinatorError::state_budget(
                        StateBudgetFailureCode::ItemCapacity,
                    ));
                }
                scope.insert_edge(from_id, to_id)?;
            }
            AcceptedGraphMutation::Close { reason } => {
                let scope = self.session_mut(session_key)?;
                scope.pending_close_reason = Some(reason);
            }
        }

        let event_time = fragment.event_time;
        let scope = self.session_mut(session_key)?;
        scope.receipts.insert(fragment.record_id, receipt);
        scope.version = scope.version.saturating_add(1);
        scope.last_provenance = fragment.provenance.clone();
        scope.last_stable_order = fragment.stable_tie_break;
        scope.last_source_position = fragment.source_position;
        if event_time.is_some() {
            scope.last_event_time = event_time;
        }
        if fragment.source_position < scope.first_source_position {
            scope.first_source_position = fragment.source_position;
        }
        // Every accepted mutation bumps the session version, and the receipt
        // set itself is a frontier input only through that version, so one
        // invalidation here covers node, edge, and close mutations alike.
        self.frontier_stale = true;
        self.observe_event_time(event_time);
        Ok(())
    }

    fn declare_node(
        &mut self,
        session_key: StableSessionKey,
        node_key: String,
        request: Vec<u8>,
        role: GraphNodeRole,
    ) -> Result<(), SessionCoordinatorError> {
        let limits = self.limits;
        {
            let scope = self.session_mut(session_key)?;
            if scope.nodes.len() >= limits.max_nodes_per_session {
                return Err(SessionCoordinatorError::state_budget(
                    StateBudgetFailureCode::ItemCapacity,
                ));
            }
            if request.len() > limits.max_request_bytes_per_session {
                return Err(SessionCoordinatorError::state_budget(
                    StateBudgetFailureCode::ByteCapacity,
                ));
            }
        }
        let request_handle = {
            let mut builder = self.builder.borrow_mut();
            let mut programs = self.programs.borrow_mut();
            builder
                .try_transaction(|builder| {
                    programs.try_transaction(|programs| {
                        let content = builder.intern_raw(&request)?;
                        programs.node(
                            None,
                            &[aiperf_core::segment_store::program::PromptItem::Transcript(
                                content,
                            )],
                            0,
                            0,
                            builder,
                        )
                    })
                })
                .map_err(|_| {
                    SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
                })?
        };
        // ProgramId is Copy, so retentional charge is node_key only.
        let lease = self
            .state_budget
            .try_acquire(1, node_key.len())
            .map_err(map_budget_error)?;
        let scope = self.session_mut(session_key)?;
        let record_id = scope.node_record_id(&node_key);
        let inserted = scope.declare_node(record_id, node_key, request_handle, role, lease)?;
        // Pin the request root only when a node was actually declared, and
        // only after the writers' transaction committed above.
        if inserted {
            self.retained_frontier.track(request_handle);
        }
        Ok(())
    }

    fn session_mut(
        &mut self,
        session_key: StableSessionKey,
    ) -> Result<&mut GraphSessionScope, SessionCoordinatorError> {
        self.sessions
            .get_mut(&session_key)
            .ok_or_else(|| SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor))
    }

    async fn drain_ready(
        &mut self,
        session_key: StableSessionKey,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        while let Some(record_id) = self
            .sessions
            .get_mut(&session_key)
            .and_then(|scope| scope.ready.pop_front())
        {
            let action = self.build_graph_action(session_key, record_id)?;
            let action_id = action.action_id();
            output.send_action(action).await?;
            self.next_global_sequence = self.next_global_sequence.saturating_add(1);
            self.frontier_stale = true;
            self.in_flight.insert(action_id, (session_key, record_id));
            let scope = self.session_mut(session_key)?;
            scope.last_action = Some(action_id);
            scope.causal_ordinal = scope.causal_ordinal.saturating_add(1);
            if let Some(node) = scope.nodes.get_mut(&record_id) {
                node.action_id = Some(action_id);
            }
        }
        self.settle_pending_close(session_key, output).await?;
        self.publish_frontier(output).await
    }

    /// Build one graph-node action over the node's authored request bytes.
    ///
    /// The identity is a pure function of program digest, session key,
    /// incorporated record causes, and the session's causal ordinal, so
    /// re-deriving it after a restart yields the identical [`StableActionId`]
    /// and a retried trial never becomes a second graph node.
    fn build_graph_action(
        &self,
        session_key: StableSessionKey,
        record_id: StableRecordId,
    ) -> Result<ExecutableDatasetAction, SessionCoordinatorError> {
        let scope = self.sessions.get(&session_key).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let node = scope.nodes.get(&record_id).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let node_key = node.node_key.clone().into_boxed_str().into_string();
        let request = node.request_handle;
        let action_id = stable_action_id_from_causes(
            self.program_semantic_digest.as_bytes(),
            session_key,
            scope.receipts.keys().copied(),
            DatasetActionKind::GraphNode,
            scope.causal_ordinal,
        );
        let predecessors: SmallVec<[StableActionId; 2]> = scope.last_action.into_iter().collect();
        let envelope = acquire_retained(&self.state_budget, node_key.len())?;
        ExecutableDatasetAction::new(
            action_id,
            session_key,
            predecessors,
            scope.last_event_time,
            scope.last_stable_order,
            scope.last_source_position,
            scope.last_provenance.clone(),
            DatasetActionV1::GraphNode(SessionGraphAction { node_key, request }),
            ActionContentLeaseSet::from_retained(envelope),
        )
        .map_err(map_budget_error)
    }

    async fn settle_pending_close(
        &mut self,
        session_key: StableSessionKey,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        let Some(scope) = self.sessions.get(&session_key) else {
            return Ok(());
        };
        // An authored close is terminal only once every declared node is
        // terminal: a node still waiting on a hidden parent is not closure.
        if scope.pending_close_reason.is_none()
            || scope.is_terminal_emitted
            || !scope.ready.is_empty()
            || !scope.is_quiescent()
        {
            return Ok(());
        }
        let action = self.build_terminal_action(session_key)?;
        output.send_action(action).await?;
        self.next_global_sequence = self.next_global_sequence.saturating_add(1);
        self.frontier_stale = true;
        let scope = self.session_mut(session_key)?;
        scope.is_terminal_emitted = true;
        scope.pending_close_reason = None;
        Ok(())
    }

    fn build_terminal_action(
        &self,
        session_key: StableSessionKey,
    ) -> Result<ExecutableDatasetAction, SessionCoordinatorError> {
        let scope = self.sessions.get(&session_key).ok_or_else(|| {
            SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
        })?;
        let reason = scope
            .pending_close_reason
            .clone()
            .ok_or_else(|| {
                SessionCoordinatorError::session(SessionFailureCode::MissingPredecessor)
            })?
            .into_boxed_str()
            .into_string();
        let action_id = stable_action_id_from_causes(
            self.program_semantic_digest.as_bytes(),
            session_key,
            scope.receipts.keys().copied(),
            DatasetActionKind::SessionTerminal,
            scope.causal_ordinal,
        );
        let predecessors: SmallVec<[StableActionId; 2]> = scope.last_action.into_iter().collect();
        let envelope = acquire_retained(&self.state_budget, reason.capacity())?;
        ExecutableDatasetAction::new(
            action_id,
            session_key,
            predecessors,
            scope.last_event_time,
            scope.last_stable_order,
            scope.last_source_position,
            scope.last_provenance.clone(),
            DatasetActionV1::SessionTerminal(SessionTerminalAction { reason }),
            ActionContentLeaseSet::from_retained(envelope),
        )
        .map_err(map_budget_error)
    }

    async fn apply_watermark(
        &mut self,
        watermark: SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        // Format-proven completeness is recorded here; the closure policy that
        // consumes it belongs to the inferred-closure owner.
        self.observe_event_time(Some(watermark.through));
        self.publish_frontier(output).await
    }

    async fn apply_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        match event {
            ActionExecutionEvent::Admitted(_)
            | ActionExecutionEvent::FirstToken(_)
            | ActionExecutionEvent::SessionUpdate(_) => Ok(()),
            ActionExecutionEvent::Terminal(receipt) => {
                // Keyed by the stable logical action, never the physical
                // trial: a retried trial resolves the same graph node, and
                // a second terminal for one action finds nothing to resolve.
                let Some((session_key, record_id)) =
                    self.in_flight.remove(&receipt.event.action_id)
                else {
                    return Ok(());
                };
                if let Some(scope) = self.sessions.get_mut(&session_key) {
                    scope.mark_terminal(record_id);
                    // `mark_terminal` advances the session version, which is a
                    // frontier digest input even when nothing is released.
                    self.frontier_stale = true;
                }
                self.drain_ready(session_key, output).await
            }
        }
    }

    async fn seal_finite(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        self.publish_frontier(output).await?;
        Ok(SessionSealReceipt {
            digest: self.seal_digest(&seal),
            causal_frontier: self.causal_frontier.clone(),
        })
    }

    fn seal_digest(&self, seal: &SourceSeal) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.stream.session.agent_graph.seal.v1");
        hasher.update(seal.digest.as_bytes());
        hasher.update(
            &seal
                .final_position
                .map_or(u64::MAX, SourcePosition::get)
                .to_le_bytes(),
        );
        hasher.update(self.stream_identity.as_bytes());
        hasher.update(&(self.sessions.len() as u64).to_le_bytes());
        for (session_key, scope) in &self.sessions {
            hasher.update(session_key.as_bytes());
            hasher.update(&scope.version.to_le_bytes());
        }
        ContentDigest::from_bytes(*hasher.finalize().as_bytes())
    }

    /// Derive the causal frontier from current retained state.
    fn derive_frontier(&self) -> SessionCausalFrontier {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.stream.session.agent_graph.frontier.v1");
        hasher.update(&self.next_global_sequence.to_le_bytes());
        for (session_key, scope) in &self.sessions {
            hasher.update(session_key.as_bytes());
            hasher.update(&scope.version.to_le_bytes());
        }
        SessionCausalFrontier {
            through_sequence: GlobalSequence::new(self.next_global_sequence),
            event_time: self.latest_event_time,
            digest: ContentDigest::from_bytes(*hasher.finalize().as_bytes()),
        }
    }

    async fn publish_frontier(
        &mut self,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        // Only re-derive when a digest input moved. The published value is
        // identical either way, so this changes cost, not emitted bytes: a
        // drain that releases nothing must not re-hash every live session.
        if self.frontier_stale {
            self.causal_frontier = self.derive_frontier();
            self.frontier_stale = false;
        }
        output
            .advance_causal_frontier(self.causal_frontier.clone())
            .await
    }

    fn observe_event_time(&mut self, event_time: Option<EventTimeUtc>) {
        let Some(candidate) = event_time else {
            return;
        };
        let observed = match self.latest_event_time {
            Some(existing) if existing >= candidate => existing,
            _ => candidate,
        };
        // The event-time watermark is carried by the published frontier even
        // though it is not part of its digest, so a monotonic advance must
        // invalidate the retained frontier too.
        if self.latest_event_time != Some(observed) {
            self.latest_event_time = Some(observed);
            self.frontier_stale = true;
        }
    }
}

#[async_trait(?Send)]
impl StreamingSessionCoordinator for StreamingAgentGraphCoordinator {
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;

        self.retained_frontier.record_memory(tracker);
        tracker.btree("streaming.agent_graph.sessions", &self.sessions);
        tracker.btree("streaming.agent_graph.in_flight", &self.in_flight);
        for scope in self.sessions.values() {
            tracker.btree("streaming.agent_graph.nodes", &scope.nodes);
            for node in scope.nodes.values() {
                tracker.string("streaming.agent_graph.node_key", &node.node_key);
            }
            tracker.btree("streaming.agent_graph.edges", &scope.edges);
            for successors in scope.edges.values() {
                tracker.small_vector("streaming.agent_graph.successors", successors);
            }
            tracker.btree("streaming.agent_graph.orphan_edges", &scope.orphan_edges);
            for predecessors in scope.orphan_edges.values() {
                tracker.small_vector("streaming.agent_graph.orphan_predecessors", predecessors);
            }
            tracker.btree("streaming.agent_graph.receipts", &scope.receipts);
            tracker.table(
                "streaming.agent_graph.ready",
                scope.ready.len(),
                scope.ready.capacity(),
                size_of::<StableRecordId>(),
            );
            if let Some(reason) = &scope.pending_close_reason {
                tracker.string("streaming.agent_graph.pending_close_reason", reason);
            }
        }
        tracker.unknown("streaming.agent_graph.shared_budget_and_leases");
    }

    fn retained_program_frontier(
        &mut self,
        arena: &aiperf_core::segment_store::program::ProgramArena,
    ) -> Result<Option<u32>, crate::streaming::eviction::RetainedFrontierError> {
        self.retained_frontier.frontier(arena)
    }

    async fn ingest(
        &mut self,
        fragment: StreamingSessionFragment,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.ingest_mutation(fragment, output).await
    }

    async fn advance_watermark(
        &mut self,
        watermark: SessionWatermark,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.apply_watermark(watermark, output).await
    }

    async fn observe_execution(
        &mut self,
        event: ActionExecutionEvent,
        output: &mut dyn DatasetActionSink,
    ) -> Result<(), SessionCoordinatorError> {
        self.apply_execution(event, output).await
    }

    async fn seal(
        &mut self,
        seal: SourceSeal,
        output: &mut dyn DatasetActionSink,
    ) -> Result<SessionSealReceipt, SessionCoordinatorError> {
        self.seal_finite(seal, output).await
    }
}

/// Mutation vocabulary this program accepts, already projected to its content.
#[derive(Debug)]
enum AcceptedGraphMutation {
    Node {
        node_key: String,
        request: Vec<u8>,
        role: GraphNodeRole,
    },
    Edge {
        from: String,
        to: String,
    },
    Close {
        reason: String,
    },
}

impl AcceptedGraphMutation {
    /// Project one mutation onto this program's content.
    ///
    /// The mutation is taken by `&mut` because the fragment that carries it is
    /// consumed by the same ingest call: the node key, request bytes, edge
    /// endpoints, and close reason are moved into graph state instead of being
    /// copied out of a fragment that is dropped immediately afterwards.
    fn classify(mutation: &mut SessionMutationV1) -> Result<Self, SessionCoordinatorError> {
        match mutation {
            SessionMutationV1::GraphNode(node) => Ok(Self::Node {
                node_key: std::mem::take(&mut node.node_key),
                request: std::mem::take(&mut node.request),
                role: GraphNodeRole::Llm,
            }),
            SessionMutationV1::GraphEdge(edge) => Ok(Self::Edge {
                from: std::mem::take(&mut edge.from),
                to: std::mem::take(&mut edge.to),
            }),
            // A recorded agent event is retained as inert graph state: it
            // orders successors but never reaches an endpoint.
            SessionMutationV1::AgentEvent(event) => Ok(Self::Node {
                node_key: format!("{}#{}", event.event_kind, event.event_ordinal),
                request: std::mem::take(&mut event.payload),
                role: GraphNodeRole::InertRecorded,
            }),
            SessionMutationV1::SessionClose(close) => Ok(Self::Close {
                reason: std::mem::take(&mut close.reason),
            }),
            // The `conversation` program owns these; neither program silently
            // ignores the other's fragments.
            SessionMutationV1::ConversationTurn(_)
            | SessionMutationV1::DeferredRecordedRequest(_) => Err(
                SessionCoordinatorError::session(SessionFailureCode::UnsupportedMutation),
            ),
        }
    }

    fn canonical_content_digest(&self) -> ContentDigest {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"aiperf.stream.session.agent_graph.content.v1");
        match self {
            Self::Node {
                node_key,
                request,
                role,
            } => {
                hasher.update(&[0u8]);
                hasher.update(&[u8::from(matches!(role, GraphNodeRole::InertRecorded))]);
                hasher.update(&(node_key.len() as u64).to_le_bytes());
                hasher.update(node_key.as_bytes());
                hasher.update(&(request.len() as u64).to_le_bytes());
                hasher.update(request);
            }
            Self::Edge { from, to } => {
                hasher.update(&[1u8]);
                hasher.update(&(from.len() as u64).to_le_bytes());
                hasher.update(from.as_bytes());
                hasher.update(&(to.len() as u64).to_le_bytes());
                hasher.update(to.as_bytes());
            }
            Self::Close { reason } => {
                hasher.update(&[2u8]);
                hasher.update(&(reason.len() as u64).to_le_bytes());
                hasher.update(reason.as_bytes());
            }
        }
        ContentDigest::from_bytes(*hasher.finalize().as_bytes())
    }
}

fn acquire_retained(
    budget: &StreamingResourceBudget,
    bytes: usize,
) -> Result<crate::streaming::unit::RetainedContentLease, SessionCoordinatorError> {
    let lease = budget.try_acquire(1, bytes).map_err(map_budget_error)?;
    Ok(SessionFragmentLease::try_from(lease)
        .map_err(map_budget_error)?
        .into_retained())
}

const fn map_budget_error(error: BudgetError) -> SessionCoordinatorError {
    match error {
        BudgetError::CapacityUnavailable
        | BudgetError::RequestExceedsCapacity
        | BudgetError::ActionPayloadUndercharged { .. } => {
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ByteCapacity)
        }
        _ => SessionCoordinatorError::state_budget(StateBudgetFailureCode::ItemCapacity),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use crate::streaming::{
        action::{ActionEventIdentity, ActionTerminalDisposition, ActionTerminalReceipt},
        budget::BudgetLimits,
        identity::{
            ActionAttemptId, ImmutableObjectIdentity, LogicalReplayRunId, SessionOwnershipEpoch,
            stable_session_key,
        },
        progress::StreamRunIdentity,
        reliability::{
            OrdinaryStreamingIssue, StreamingIssueReportError, StreamingIssueReportStatus,
            StreamingIssueReporterEndpoint, StreamingIssueReporterHandle,
        },
        unit::{GraphEdgeFragment, GraphNodeFragment, SessionCloseFragment},
    };

    const NAMESPACE: &[u8] = b"aiperf.test.agent-graph.frontier";

    #[derive(Default)]
    struct CollectingSink {
        actions: Vec<ExecutableDatasetAction>,
        frontiers: Vec<SessionCausalFrontier>,
    }

    #[async_trait(?Send)]
    impl DatasetActionSink for CollectingSink {
        async fn send_action(
            &mut self,
            action: ExecutableDatasetAction,
        ) -> Result<(), SessionCoordinatorError> {
            self.actions.push(action);
            Ok(())
        }

        async fn advance_causal_frontier(
            &mut self,
            frontier: SessionCausalFrontier,
        ) -> Result<(), SessionCoordinatorError> {
            self.frontiers.push(frontier);
            Ok(())
        }
    }

    fn node_fragment(
        fragment_budget: &StreamingResourceBudget,
        session: &str,
        node_key: &str,
        event_time_ms: Option<i64>,
    ) -> StreamingSessionFragment {
        let content = node_key.as_bytes();
        let lease = SessionFragmentLease::try_from(
            fragment_budget
                .try_acquire(1, content.len())
                .expect("fragment charge fits the harness budget"),
        )
        .expect("one-item fragment lease");
        StreamingSessionFragment {
            record_id: stable_record_id_from_key(NAMESPACE, node_key.as_bytes()),
            session_key: stable_session_key(NAMESPACE, session.as_bytes()),
            source_position: SourcePosition::new(0),
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            event_time: event_time_ms
                .map(|ms| EventTimeUtc::new(ms * 1_000_000).expect("non-negative event time")),
            stable_tie_break: StableOrderKey::from_bytes([5u8; 32]),
            predecessors: SmallVec::new(),
            mutation: SessionMutationV1::GraphNode(GraphNodeFragment {
                node_key: node_key.to_owned(),
                request: content.to_vec(),
            }),
            provenance: UnitProvenance {
                source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                source_position: SourcePosition::new(0),
                format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
            },
            lease,
        }
    }

    fn edge_fragment(
        fragment_budget: &StreamingResourceBudget,
        session: &str,
        record: &str,
        from: &str,
        to: &str,
    ) -> StreamingSessionFragment {
        let lease = SessionFragmentLease::try_from(
            fragment_budget
                .try_acquire(1, from.len() + to.len())
                .expect("fragment charge fits the harness budget"),
        )
        .expect("one-item fragment lease");
        StreamingSessionFragment {
            record_id: stable_record_id_from_key(NAMESPACE, record.as_bytes()),
            session_key: stable_session_key(NAMESPACE, session.as_bytes()),
            source_position: SourcePosition::new(0),
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            event_time: None,
            stable_tie_break: StableOrderKey::from_bytes([5u8; 32]),
            predecessors: SmallVec::new(),
            mutation: SessionMutationV1::GraphEdge(GraphEdgeFragment {
                from: from.to_owned(),
                to: to.to_owned(),
            }),
            provenance: UnitProvenance {
                source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                source_position: SourcePosition::new(0),
                format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
            },
            lease,
        }
    }

    fn terminal_event(action_id: StableActionId) -> ActionExecutionEvent {
        ActionExecutionEvent::Terminal(ActionTerminalReceipt {
            event: ActionEventIdentity {
                action_id,
                attempt_id: ActionAttemptId::from_bytes([0x33; 32]),
                ownership_epoch: SessionOwnershipEpoch::new(0),
                event_ordinal: 0,
            },
            disposition: ActionTerminalDisposition::Completed,
        })
    }

    fn watermark_at(ms: i64) -> SessionWatermark {
        SessionWatermark {
            through: EventTimeUtc::new(ms * 1_000_000).expect("non-negative watermark"),
            digest: ContentDigest::from_bytes([0x78; 32]),
        }
    }

    #[derive(Debug, Default)]
    struct SilentReporter;

    #[async_trait(?Send)]
    impl StreamingIssueReporterEndpoint for SilentReporter {
        async fn report(
            &self,
            _issue: OrdinaryStreamingIssue,
        ) -> Result<StreamingIssueReportStatus, StreamingIssueReportError> {
            Ok(StreamingIssueReportStatus::Accepted)
        }
    }

    fn harness(
        state_budget: &StreamingResourceBudget,
    ) -> (
        StreamingAgentGraphCoordinator,
        Rc<RefCell<aiperf_core::segment_store::program::ProgramBuilder>>,
    ) {
        let builder = Rc::new(RefCell::new(LayeredSegmentBuilder::new()));
        let programs = Rc::new(RefCell::new(
            aiperf_core::segment_store::program::ProgramBuilder::default(),
        ));
        let context = StreamingSessionPrepareContext {
            program_semantic_digest: ContentDigest::from_bytes([1u8; 32]),
            run: StreamRunIdentity::new(LogicalReplayRunId::from_bytes([2u8; 32])),
            stream_semantic_digest: ContentDigest::from_bytes([4u8; 32]),
            source_identity: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            session_state_budget: state_budget.clone(),
            issue_reporter: StreamingIssueReporterHandle::new(SilentReporter),
            builder,
            programs: programs.clone(),
            tokenizer: Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            graph_window_sink: None,
            graph_node_metadata: None,
        };
        let coordinator = StreamingAgentGraphCoordinator::new(
            AgentGraphProgramConfig {
                max_active_sessions: 4,
                max_nodes_per_session: 16,
                max_orphan_edges_per_session: 16,
                max_request_bytes_per_session: 1 << 20,
            },
            &context,
        );
        (coordinator, programs)
    }

    fn close_fragment(
        fragment_budget: &StreamingResourceBudget,
        session: &str,
        record: &str,
    ) -> StreamingSessionFragment {
        let lease = SessionFragmentLease::try_from(
            fragment_budget.try_acquire(1, 0).expect("fragment charge"),
        )
        .expect("one-item fragment lease");
        StreamingSessionFragment {
            record_id: stable_record_id_from_key(NAMESPACE, record.as_bytes()),
            session_key: stable_session_key(NAMESPACE, session.as_bytes()),
            source_position: SourcePosition::new(0),
            source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
            event_time: None,
            stable_tie_break: StableOrderKey::from_bytes([5u8; 32]),
            predecessors: SmallVec::new(),
            mutation: SessionMutationV1::SessionClose(SessionCloseFragment {
                reason: "test".to_owned(),
            }),
            provenance: UnitProvenance {
                source_partition: ImmutableObjectIdentity::from_bytes([3u8; 32]),
                source_position: SourcePosition::new(0),
                format_semantic_digest: ContentDigest::from_bytes([11u8; 32]),
            },
            lease,
        }
    }

    #[test]
    fn refused_declaration_does_not_add_a_retained_pin() {
        let state = StreamingResourceBudget::new(BudgetLimits {
            max_items: 1,
            max_bytes: 1 << 20,
        })
        .expect("budget");
        let fragments = StreamingResourceBudget::new(BudgetLimits {
            max_items: 4,
            max_bytes: 1 << 20,
        })
        .expect("fragment budget");
        let (mut coordinator, programs) = harness(&state);
        let session_key = stable_session_key(NAMESPACE, b"s");
        coordinator
            .admit_session(session_key, &close_fragment(&fragments, "s", "r0"))
            .expect("admit");
        coordinator
            .declare_node(
                session_key,
                "first".to_owned(),
                b"first".to_vec(),
                GraphNodeRole::Llm,
            )
            .expect("first node consumes the retained item");
        let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        coordinator.record_memory(&mut tracker);
        let census = tracker.finish();
        assert!(census.components.iter().any(|row| {
            row.name == "streaming.retained_program_frontier.unpriced" && row.elements == 1
        }));
        assert!(
            census
                .components
                .iter()
                .any(|row| row.name == "streaming.agent_graph.node_key" && row.accounted_bytes > 0)
        );
        assert_eq!(coordinator.retained_frontier.priced_query_count(), 0);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
        );
        assert!(
            coordinator
                .declare_node(
                    session_key,
                    "refused".to_owned(),
                    b"refused".to_vec(),
                    GraphNodeRole::Llm
                )
                .is_err()
        );
        assert_eq!(coordinator.retained_frontier.total_pins(), 1);
        assert_eq!(
            coordinator.scope(session_key).expect("scope").node_count(),
            1
        );
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0),
            "refusal after publication never pins an undeclared node",
        );
    }

    /// A declared node's request root is pinned once; a redeclaration of the
    /// same node identity is a no-op and must not pin the root twice.
    #[test]
    fn redeclared_node_does_not_double_pin_its_request_root() {
        let state = StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: 1 << 20,
        })
        .expect("budget");
        let fragments = StreamingResourceBudget::new(BudgetLimits {
            max_items: 4,
            max_bytes: 1 << 20,
        })
        .expect("fragment budget");
        let (mut coordinator, programs) = harness(&state);
        let session_key = stable_session_key(NAMESPACE, b"s");
        coordinator
            .admit_session(session_key, &close_fragment(&fragments, "s", "r0"))
            .expect("admit");

        coordinator
            .declare_node(
                session_key,
                "n0".to_owned(),
                b"request".to_vec(),
                GraphNodeRole::Llm,
            )
            .expect("declare");
        assert_eq!(coordinator.retained_frontier.total_pins(), 1);
        assert_eq!(
            coordinator
                .retained_program_frontier(programs.borrow().arena())
                .expect("price"),
            Some(0)
        );

        coordinator
            .declare_node(
                session_key,
                "n0".to_owned(),
                b"request-again".to_vec(),
                GraphNodeRole::Llm,
            )
            .expect("redeclaration is absorbed");
        assert_eq!(
            coordinator.retained_frontier.total_pins(),
            1,
            "redeclaration tracks nothing new"
        );
        assert_eq!(
            coordinator.scope(session_key).expect("scope").nodes.len(),
            1,
            "the node identity is declared once"
        );
    }

    #[tokio::test]
    async fn edge_before_target_is_parked_once_and_waits_for_terminal() {
        let (state, fragments) = frontier_budgets();
        let (mut coordinator, _programs) = harness(&state);
        coordinator.limits.max_orphan_edges_per_session = 1;
        let session_key = stable_session_key(NAMESPACE, b"s");
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(node_fragment(&fragments, "s", "parent", None), &mut sink)
            .await
            .expect("parent is admitted and released");
        let parent_action = sink.actions.first().expect("parent action").action_id();

        coordinator
            .ingest(
                edge_fragment(&fragments, "s", "edge-0", "parent", "child"),
                &mut sink,
            )
            .await
            .expect("edge is parked on its undeclared target");
        assert_eq!(sink.actions.len(), 1, "the edge releases no new action");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .orphan_edge_count(),
            1
        );

        coordinator
            .ingest(
                edge_fragment(&fragments, "s", "edge-0-replay", "parent", "child"),
                &mut sink,
            )
            .await
            .expect("an identical edge does not consume the bound twice");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .orphan_edge_count(),
            1
        );
        let error = coordinator
            .ingest(
                edge_fragment(&fragments, "s", "edge-1", "parent", "other"),
                &mut sink,
            )
            .await
            .expect_err("a second distinct orphan exceeds the configured bound");
        assert_eq!(
            error,
            SessionCoordinatorError::state_budget(StateBudgetFailureCode::ItemCapacity)
        );

        coordinator
            .ingest(node_fragment(&fragments, "s", "child", None), &mut sink)
            .await
            .expect("child declaration resolves its parked predecessor");
        assert_eq!(
            sink.actions.len(),
            1,
            "the child waits for its nonterminal parent"
        );
        let child_id = coordinator
            .scope(session_key)
            .expect("scope")
            .node_record_id("child");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .orphan_edge_count(),
            0
        );
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .nodes
                .get(&child_id)
                .expect("child node")
                .pending_predecessors,
            1
        );

        coordinator
            .observe_execution(terminal_event(parent_action), &mut sink)
            .await
            .expect("parent terminal releases its child");
        assert_eq!(sink.actions.len(), 2, "exactly one child action is emitted");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .nodes
                .get(&child_id)
                .expect("child node")
                .state,
            GraphNodeState::Released
        );
    }

    #[tokio::test]
    async fn waiting_target_tracks_parents_from_before_and_after_declaration() {
        let (state, fragments) = frontier_budgets();
        let (mut coordinator, _programs) = harness(&state);
        let session_key = stable_session_key(NAMESPACE, b"s");
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(node_fragment(&fragments, "s", "a", None), &mut sink)
            .await
            .expect("declare A");
        let a_action = sink.actions.last().expect("A action").action_id();
        coordinator
            .ingest(node_fragment(&fragments, "s", "b", None), &mut sink)
            .await
            .expect("declare B");
        let b_action = sink.actions.last().expect("B action").action_id();
        coordinator
            .ingest(node_fragment(&fragments, "s", "d", None), &mut sink)
            .await
            .expect("declare D");
        let d_action = sink.actions.last().expect("D action").action_id();
        assert_eq!(sink.actions.len(), 3, "A, B, and D are initially released");

        coordinator
            .ingest(
                edge_fragment(&fragments, "s", "edge-a-c", "a", "c"),
                &mut sink,
            )
            .await
            .expect("park A to C");
        coordinator
            .ingest(
                edge_fragment(&fragments, "s", "edge-b-c", "b", "c"),
                &mut sink,
            )
            .await
            .expect("park B to C");
        coordinator
            .observe_execution(terminal_event(a_action), &mut sink)
            .await
            .expect("finish A before C is declared");
        assert_eq!(sink.actions.len(), 3, "finishing A releases no C action");

        coordinator
            .ingest(node_fragment(&fragments, "s", "c", None), &mut sink)
            .await
            .expect("declare C with only B outstanding");
        let c_id = coordinator
            .scope(session_key)
            .expect("scope")
            .node_record_id("c");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .nodes
                .get(&c_id)
                .expect("C node")
                .pending_predecessors,
            1,
            "terminal A is resolved and nonterminal B remains pending"
        );
        assert_eq!(sink.actions.len(), 3, "C waits for B");

        coordinator
            .ingest(
                edge_fragment(&fragments, "s", "edge-d-c", "d", "c"),
                &mut sink,
            )
            .await
            .expect("add D to C while C is waiting");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .nodes
                .get(&c_id)
                .expect("C node")
                .pending_predecessors,
            2,
            "the new edge adds D to B's pending count"
        );
        assert_eq!(sink.actions.len(), 3, "C still waits for B and D");

        coordinator
            .observe_execution(terminal_event(b_action), &mut sink)
            .await
            .expect("finish B");
        assert_eq!(sink.actions.len(), 3, "finishing B leaves C waiting for D");
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .nodes
                .get(&c_id)
                .expect("C node")
                .pending_predecessors,
            1
        );

        coordinator
            .observe_execution(terminal_event(d_action), &mut sink)
            .await
            .expect("finish D");
        assert_eq!(
            sink.actions.len(),
            4,
            "finishing D releases exactly one C action"
        );
        assert_eq!(
            coordinator
                .scope(session_key)
                .expect("scope")
                .nodes
                .get(&c_id)
                .expect("C node")
                .state,
            GraphNodeState::Released
        );
    }

    fn frontier_budgets() -> (StreamingResourceBudget, StreamingResourceBudget) {
        let state = StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: 1 << 20,
        })
        .expect("budget");
        let fragments = StreamingResourceBudget::new(BudgetLimits {
            max_items: 16,
            max_bytes: 1 << 20,
        })
        .expect("fragment budget");
        (state, fragments)
    }

    /// Every published frontier equals a freshly derived one.
    ///
    /// `publish_frontier` reuses the retained frontier when no digest input
    /// moved. That is only sound if the staleness flag is set at every writer
    /// of the global sequence, of a session version, and of the session map, so
    /// this drives each of those transitions and re-derives independently after
    /// every published frontier.
    #[tokio::test]
    async fn published_frontier_always_matches_a_fresh_derivation() {
        let (state, fragments) = frontier_budgets();
        let (mut coordinator, _programs) = harness(&state);
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(node_fragment(&fragments, "a", "a0", Some(10)), &mut sink)
            .await
            .expect("first node is admitted and released");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier()),
            "ingest that opens a session, advances the version, and advances the sequence"
        );

        // A terminal that releases nothing still advances the session version.
        let action = sink.actions.last().expect("graph node action").action_id();
        coordinator
            .observe_execution(terminal_event(action), &mut sink)
            .await
            .expect("terminal settles");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier()),
            "a terminal that releases nothing still moves the session version"
        );

        // A watermark that closes nothing moves only the event time.
        coordinator
            .advance_watermark(watermark_at(20), &mut sink)
            .await
            .expect("watermark advances");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier()),
            "a monotonic event-time advance enters the published frontier"
        );

        // A second session key enters the digest.
        coordinator
            .ingest(node_fragment(&fragments, "b", "b0", Some(30)), &mut sink)
            .await
            .expect("second session is admitted");
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier()),
            "a new session key enters the digest"
        );
    }

    /// Publishing with no moved input must reuse the retained frontier rather
    /// than re-deriving it.
    ///
    /// The retained value is poisoned with a sentinel first: a re-derivation
    /// would overwrite it, so observing the sentinel at the sink proves the
    /// digest was not recomputed.
    #[tokio::test]
    async fn publish_frontier_reuses_the_retained_value_when_no_input_moved() {
        let (state, fragments) = frontier_budgets();
        let (mut coordinator, _programs) = harness(&state);
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(node_fragment(&fragments, "a", "a0", Some(10)), &mut sink)
            .await
            .expect("node is admitted and released");
        assert!(
            !coordinator.frontier_stale,
            "the ingest published a freshly derived frontier"
        );

        let sentinel = SessionCausalFrontier {
            through_sequence: GlobalSequence::new(4242),
            event_time: None,
            digest: ContentDigest::from_bytes([0xAB; 32]),
        };
        coordinator.causal_frontier = sentinel.clone();

        coordinator
            .publish_frontier(&mut sink)
            .await
            .expect("publish with nothing changed");

        assert_eq!(
            sink.frontiers.last(),
            Some(&sentinel),
            "nothing moved, so the retained frontier is republished without re-derivation"
        );
        assert_eq!(
            coordinator.causal_frontier, sentinel,
            "the retained frontier is left untouched"
        );
    }

    /// A moved input must re-derive, and the re-derived value must be the same
    /// bytes a from-scratch derivation produces.
    #[tokio::test]
    async fn publish_frontier_rederives_after_a_session_version_moves() {
        let (state, fragments) = frontier_budgets();
        let (mut coordinator, _programs) = harness(&state);
        let mut sink = CollectingSink::default();

        coordinator
            .ingest(node_fragment(&fragments, "a", "a0", Some(10)), &mut sink)
            .await
            .expect("first node is admitted and released");

        let sentinel = SessionCausalFrontier {
            through_sequence: GlobalSequence::new(4242),
            event_time: None,
            digest: ContentDigest::from_bytes([0xAB; 32]),
        };
        coordinator.causal_frontier = sentinel.clone();

        // A second node moves the session version and the global sequence.
        coordinator
            .ingest(node_fragment(&fragments, "a", "a1", Some(20)), &mut sink)
            .await
            .expect("second node is admitted and released");

        assert_ne!(
            sink.frontiers.last(),
            Some(&sentinel),
            "a moved input re-derives the frontier"
        );
        assert_eq!(
            sink.frontiers.last(),
            Some(&coordinator.derive_frontier()),
            "the re-derived value is the from-scratch value"
        );
    }

    /// The action identity folds the session's receipts in their sorted
    /// `BTreeMap` key order, not in arrival order.
    ///
    /// This is the obstacle to a per-arrival "running digest": a receipt whose
    /// key sorts before an already-folded one changes the bytes of every cause
    /// that follows it, so no incremental fold over the arrival sequence can
    /// reproduce the sorted-set identity. Any such optimization would change
    /// the emitted [`StableActionId`].
    #[test]
    fn action_identity_folds_receipts_in_sorted_key_order() {
        let program = [0x11u8; 32];
        let session = stable_session_key(NAMESPACE, b"s");
        let mut sorted: Vec<StableRecordId> = ["n0", "n1", "n3", "n5"]
            .into_iter()
            .map(|key| stable_record_id_from_key(NAMESPACE, key.as_bytes()))
            .collect();
        sorted.sort();
        // Reverse arrival is guaranteed to differ from the sorted key order for
        // any two distinct identities, so the fixture does not depend on how a
        // particular hash happens to sort.
        let arrived: Vec<StableRecordId> = sorted.iter().rev().copied().collect();

        assert_ne!(
            arrived, sorted,
            "the fixture must arrive out of key order to prove anything"
        );
        assert_ne!(
            stable_action_id_from_causes(
                &program,
                session,
                arrived.iter().copied(),
                DatasetActionKind::GraphNode,
                0,
            ),
            stable_action_id_from_causes(
                &program,
                session,
                sorted.iter().copied(),
                DatasetActionKind::GraphNode,
                0,
            ),
            "an arrival-order fold cannot reproduce the sorted-set identity"
        );
    }
}
