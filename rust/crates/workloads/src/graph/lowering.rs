// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Canonical authored DAG to graph lowering.
//!
//! The lowering keeps the behavior while deleting the credit protocol:
//!
//! - a post-turn branch is an out-edge from the declaring turn;
//! - a pre-session SPAWN is a `START` entry scheduled before the root;
//! - a FORK child receives the parent's ordered prompt program;
//! - a SPAWN child starts with fresh context;
//! - a `SPAWN_JOIN` is a static requirement on every selected child's terminal
//!   channel, so the channel store owns fan-in and cannot satisfy early.
//!
//! Every static prompt item retains the dense [`aiperf_core::model::exchange::endpoint::Handle`] from
//! the direct input adapter's one shared store. No graph-private content arena
//! or alternate `Dataset` conversion is constructed.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::error::Error;
use std::fmt::{self, Display};
use std::sync::Arc;

use crate::dataset::model::{
    ConversationBranchMode, ConversationContextMode, DispatchTiming, PrerequisiteKind,
};
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::graph::channel_keys::ChannelKeyBuilder;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, ProgramId, PromptItem};
use aiperf_core::segment_store::segment::{ContentKind, MediaKind, SegmentStore};
use bytes::Bytes;

use aiperf_core::model::graph::model::{
    ChannelRequirement, ChannelSpec, ChannelType, Count, END_NODE_ID, ExecutableGraphNode,
    GraphRecord, LlmNode, LlmRequestSpec, NoRequestNode, NoRequestSpec, ParsedGraph, ReducerName,
    START_NODE_ID, StaticEdge, TraceRecord,
};

const LOWERING_VERSION: &str = "aiperf-authored-dag-v1";

/// One lowered multi-root authored input plus its unchanged shared segment store.
#[derive(Clone)]
pub(crate) struct LoweredGraphInput {
    /// Graph-per-root records and one trace referencing each graph.
    pub parsed: ParsedGraph,
    /// The dataset's immutable content-addressed segment arena.
    pub segments: Arc<dyn SegmentStore>,
}

impl fmt::Debug for LoweredGraphInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoweredGraphInput")
            .field("graphs", &self.parsed.graphs.len())
            .field("traces", &self.parsed.traces.len())
            .field("segments", &self.segments.len())
            .finish()
    }
}

/// The deepest authored conversation chain lowered on the caller's stack.
///
/// `expand_conversation` recurses through `expand_conversation_inner` and
/// `expand_branch` once per conversation-chain level, and a debug build needs
/// on the order of 9 KiB of stack per level, so a caller with a thread's 2 MiB
/// default cannot serve much more than a couple of hundred levels. Past this
/// depth the catalog is lowered on a thread whose stack is sized from the
/// catalog's own chain depth, which is what makes an authored `dag_jsonl` fork
/// chain a real bound rather than a nominal one. Typical authored chains are a
/// handful of levels deep and stay inline; a deliberately deep one (the
/// 1,000-level regression below is an example) takes the sized thread instead.
///
/// Staying inline is not free: every call
/// runs [`catalog_chain_depth`] first, including a shallow one. That
/// measurement is linear in the catalog's vertices and edges and collects each
/// conversation's branch children exactly once, so the shallow path pays one
/// bounded traversal rather than a second lowering.
const INLINE_LOWERING_DEPTH: usize = 64;

/// Stack reserved per authored conversation-chain level on the sized thread.
///
/// Seven times the measured debug cost per level, so a debug and a release
/// build both fit and a frame deeper than the measurement saw does not
/// reintroduce the abort.
const LOWERING_STACK_PER_LEVEL: usize = 64 * 1024;

/// Stack reserved on the sized lowering thread beyond the per-level cost.
const LOWERING_STACK_BASE: usize = 1024 * 1024;

// Test-only tally of branch-child entries examined while measuring chain depth.
//
// The measurement must be linear in the catalog's vertices and edges, so each
// conversation's children are collected exactly once. A quadratic traversal
// re-collects a wide node's children on every visit; this counter makes that
// regression observable without timing. Thread-local so parallel tests do not
// pollute each other's tally.
//
// Plain comments rather than `///`: rustdoc does not generate documentation for
// a macro invocation, and the workspace denies `unused_doc_comments`.
#[cfg(test)]
thread_local! {
    static CHILD_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Test-only tally of ancestor-path candidates examined by the per-expansion
// cycle witness.
//
// The witness asks whether the conversation about to be expanded is already on
// the active path. A `Vec` scan answers it in `O(depth)`, and a nested fork
// chain probes at every level, so the tally is `O(depth^2)` over the lowering;
// a set answers it in `O(1)` and the tally is `O(depth)`.
//
// The tally is incremented by the active-path owner, not by the call site:
// once per set-backed membership test, once per element yielded by
// `ActivePath::iter`, and once per element-wise comparison of an
// `ActivePathId` against a conversation id.
//
// Moving the tally into the owner is *not* on its own enough to make scans
// unavoidable to count — an owner that exposes its `Vec` field can be scanned
// without going through any accessor. Two things make the scan countable here:
// the fields are private to the `active_path` module, so the lowering's only
// element-wise access is `iter()`; and the element type tallies its own
// comparisons, so even a scan written inside that module is counted.
//
// What this still cannot see: a scan inside the `active_path` module that
// compares through a `&str` obtained without `ActivePathId`'s `PartialEq` (for
// example `entry.as_str() == id`). That form is confined to the small owner
// module and is not detectable from the tally.
//
// Thread-local so parallel tests do not pollute each other's tally.
//
// Plain comments rather than `///`: rustdoc does not generate documentation for
// a macro invocation, and the workspace denies `unused_doc_comments`.
#[cfg(test)]
thread_local! {
    static ACTIVE_PATH_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count one active-path candidate examination.
///
/// Every comparison the cycle witness performs goes through this, so the tally
/// follows the work and not the call count.
#[cfg(test)]
fn tally_active_path_candidate() {
    ACTIVE_PATH_PROBES.with(|probes| probes.set(probes.get() + 1));
}

/// The longest conversation chain reachable from a catalog root, counted in
/// conversations.
///
/// The lowering this sizes the stack for is recursive, so the measurement must
/// not be: an explicit work list computes each conversation's depth from its
/// children's already-computed depths. Each traversal frame retains the
/// conversation's children, collected once, so the measurement is `O(V + E)`
/// rather than re-collecting a wide node's children on every visit. A back edge
/// (a cycle, which the lowering itself rejects) contributes nothing, so a
/// malformed catalog still yields a finite measurement instead of looping.
fn catalog_chain_depth(catalog: &GraphCatalog) -> usize {
    fn branch_children<'a>(catalog: &'a GraphCatalog, id: &str) -> Vec<&'a str> {
        let children = catalog
            .conversations
            .get(id)
            .map(|conversation| {
                conversation
                    .branches
                    .iter()
                    .flat_map(|branch| branch.children.iter())
                    .map(String::as_str)
                    .filter(|child| catalog.conversations.contains_key(*child))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        #[cfg(test)]
        CHILD_VISITS.with(|visits| visits.set(visits.get() + children.len()));
        children
    }

    let mut depths = HashMap::<&str, usize>::new();
    let mut on_path = HashSet::<&str>::new();
    // A frame carries the conversation's children so resuming it after a child
    // does not re-collect them: `(id, children, next child index)`.
    let mut stack = Vec::<(&str, Vec<&str>, usize)>::new();
    for root in &catalog.roots {
        let root = root.as_str();
        if !catalog.conversations.contains_key(root) || depths.contains_key(root) {
            continue;
        }
        on_path.insert(root);
        stack.push((root, branch_children(catalog, root), 0));
        while let Some((id, children, next)) = stack.pop() {
            if let Some(child) = children.get(next).copied() {
                // Resume this conversation after the child has been measured.
                stack.push((id, children, next + 1));
                if on_path.contains(child) || depths.contains_key(child) {
                    continue;
                }
                on_path.insert(child);
                stack.push((child, branch_children(catalog, child), 0));
            } else {
                on_path.remove(id);
                let depth = children
                    .iter()
                    .filter_map(|child| depths.get(child).copied())
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1);
                depths.insert(id, depth);
            }
        }
    }
    depths.values().copied().max().unwrap_or(0)
}

pub(crate) fn lower_catalog(
    catalog: &GraphCatalog,
) -> Result<LoweredGraphInput, GraphLoweringError> {
    let chain_depth = catalog_chain_depth(catalog);
    if chain_depth <= INLINE_LOWERING_DEPTH {
        return lower_catalog_inner(catalog);
    }
    // A deep authored `dag_jsonl` fork chain would otherwise spend the caller's
    // stack — the main thread's 8 MiB, or a blocking pool thread's 2 MiB — and
    // abort the process instead of returning a graph. The stack is sized from
    // the catalog's own chain depth, so the authored topology is what bounds
    // the recursion rather than the thread that happened to load it. The
    // reservation is virtual address space, committed only as the recursion
    // actually reaches it.
    //
    // This path has an operational dependency and an extra error arm: creating
    // the sized thread can fail (for example under thread or address-space
    // exhaustion), and that failure is returned as a lowering error. A graph
    // deeper than the inline threshold therefore requires the spawn to
    // succeed. Joining also reports an unwinding panic from the
    // lowering thread as an error; a stack-overflow abort (or any `panic=abort`
    // configuration) is not caught here, and the panic hook still runs while
    // the returned error discards the payload.
    let stack_size =
        LOWERING_STACK_BASE.saturating_add(chain_depth.saturating_mul(LOWERING_STACK_PER_LEVEL));
    std::thread::scope(|scope| {
        let handle = std::thread::Builder::new()
            .name("graph-dag-lowering".to_owned())
            .stack_size(stack_size)
            .spawn_scoped(scope, || lower_catalog_inner(catalog))
            .map_err(|error| {
                GraphLoweringError::Branch(format!(
                    "could not start the graph DAG lowering thread: {error}"
                ))
            })?;
        handle.join().map_err(|_| {
            GraphLoweringError::Branch("the graph DAG lowering thread panicked".to_owned())
        })?
    })
}

fn lower_catalog_inner(catalog: &GraphCatalog) -> Result<LoweredGraphInput, GraphLoweringError> {
    let compiled = compile_catalog_messages(catalog)?;
    let catalog = compiled.as_ref().unwrap_or(catalog);
    let mut parsed = ParsedGraph::default();
    for root_id in &catalog.roots {
        let root = catalog.conversations.get(root_id).ok_or_else(|| {
            GraphLoweringError::Branch(format!("DAG root {root_id:?} is not in its catalog"))
        })?;
        let graph_name = format!("dag:{}", root.id);
        let graph = GraphBuilder::new(catalog).lower_root(root)?;
        parsed.graphs.insert(graph_name.clone(), graph);
        parsed.traces.push(TraceRecord {
            id: root.id.clone(),
            graph_ref: Some(graph_name),
            initial_state: BTreeMap::new(),
        });
    }

    Ok(LoweredGraphInput {
        parsed,
        segments: catalog.segments.clone(),
    })
}

#[derive(Clone)]
pub(crate) struct GraphCatalog {
    pub(crate) conversations: HashMap<String, CatalogConversation>,
    pub(crate) roots: Vec<String>,
    pub(crate) segments: Arc<dyn SegmentStore>,
}

fn compile_context_message(
    store: &mut LayeredSegmentBuilder,
    handle: Handle,
    role: &str,
) -> Result<Handle, GraphLoweringError> {
    let payload = store
        .required_node(handle)
        .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
    match payload.kind() {
        ContentKind::Message => Ok(handle),
        ContentKind::Text => {
            let bytes = store
                .view(handle)
                .and_then(|view| store.bytes(view))
                .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
            let content = std::str::from_utf8(bytes).map_err(|error| {
                GraphLoweringError::Branch(format!("text handle {handle} is not UTF-8: {error}"))
            })?;
            let wire = serde_json::to_vec(&serde_json::json!({"role": role, "content": content}))
                .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
            store
                .intern_message(role, Bytes::from(wire), Vec::<u32>::new())
                .map_err(|error| GraphLoweringError::Branch(error.to_string()))
        }
        payload => Err(GraphLoweringError::Payload {
            handle,
            expected: "message or text-only context",
            actual: payload.kind_name(),
        }),
    }
}

fn compile_catalog_messages(
    catalog: &GraphCatalog,
) -> Result<Option<GraphCatalog>, GraphLoweringError> {
    let needs_compilation = catalog.conversations.values().any(|conversation| {
        conversation.system.is_some()
            || conversation.user_context.is_some()
            || conversation.turns.iter().any(|turn| {
                !turn.content.is_empty()
                    || (turn.messages.is_empty() && turn.raw_messages.is_some())
            })
    });
    if !needs_compilation {
        return Ok(None);
    }
    let mut compiled = catalog.clone();
    let mut store = LayeredSegmentBuilder::over(catalog.segments.clone())
        .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
    let mut ids = compiled.conversations.keys().cloned().collect::<Vec<_>>();
    ids.sort();
    for id in ids {
        let conversation = compiled.conversations.get_mut(&id).ok_or_else(|| {
            GraphLoweringError::Branch("catalog changed during compilation".into())
        })?;
        conversation.system = conversation
            .system
            .map(|handle| compile_context_message(&mut store, handle, "system"))
            .transpose()?;
        conversation.user_context = conversation
            .user_context
            .map(|handle| compile_context_message(&mut store, handle, "user"))
            .transpose()?;
        for (turn_index, turn) in conversation.turns.iter_mut().enumerate() {
            if turn.raw_payload {
                continue;
            }
            if let Some(source) = turn.raw_messages.filter(|_| turn.messages.is_empty()) {
                turn.messages =
                    aiperf_core::model::graph::segment::compile_message_array(&mut store, source)
                        .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
            }
            for (kind, handles) in &turn.content {
                if *kind != MediaKind::Text {
                    return Err(GraphLoweringError::UnsupportedTurn {
                        conversation_id: conversation.id.clone(),
                        turn_index,
                        reason: format!(
                            "{kind:?} content requires an endpoint-specific multimodal materializer"
                        ),
                    });
                }
                for handle in handles {
                    turn.messages.push(compile_context_message(
                        &mut store,
                        *handle,
                        turn.role.as_deref().unwrap_or("user"),
                    )?);
                }
            }
            turn.content.clear();
        }
    }
    compiled.segments = Arc::new(
        store
            .freeze()
            .map_err(|error| GraphLoweringError::Branch(error.to_string()))?,
    );
    Ok(Some(compiled))
}

#[derive(Clone)]
pub(crate) struct CatalogConversation {
    pub(crate) id: String,
    pub(crate) context_mode: ConversationContextMode,
    pub(crate) system: Option<Handle>,
    pub(crate) user_context: Option<Handle>,
    pub(crate) turns: Vec<CatalogTurn>,
    pub(crate) branches: Vec<CatalogBranch>,
}

#[derive(Clone)]
pub(crate) struct CatalogBranch {
    pub(crate) id: String,
    pub(crate) children: Vec<String>,
    pub(crate) mode: ConversationBranchMode,
    pub(crate) dispatch_timing: DispatchTiming,
    pub(crate) background: bool,
}

#[derive(Clone)]
pub(crate) struct CatalogTurn {
    /// Synthesized request-free orchestrator semantics, absent for inference.
    pub(crate) no_request: Option<NoRequestSpec>,
    pub(crate) messages: Vec<Handle>,
    pub(crate) raw_messages: Option<Handle>,
    pub(crate) raw_payload: bool,
    pub(crate) content: Vec<(MediaKind, Vec<Handle>)>,
    pub(crate) role: Option<String>,
    pub(crate) model: Option<String>,
    pub(crate) endpoint: Option<String>,
    pub(crate) streaming: Option<bool>,
    pub(crate) max_tokens: Option<u32>,
    /// Authored tokens of this turn's own messages, excluding tools.
    pub(crate) input_tokens: Option<u64>,
    /// Authored tokens of this turn's own `tools`; zero without them.
    pub(crate) tool_tokens: u64,
    pub(crate) timestamp_ms: Option<f64>,
    /// Authored position on the dataset timeline (`dag_jsonl` turn
    /// `timestamp`), stamped into node metadata only; unlike `timestamp_ms` it
    /// never schedules the node by itself. The loop scenario and a profiling
    /// `fixed_schedule` read it from there (`recorded_schedule`).
    pub(crate) recorded_timestamp_ms: Option<f64>,
    pub(crate) delay_ms: Option<f64>,
    pub(crate) tools: Option<Handle>,
    pub(crate) raw_system: Option<Handle>,
    pub(crate) extra_body: Option<Handle>,
    pub(crate) extra_headers: Option<Handle>,
    pub(crate) request_parameters: Option<Handle>,
    pub(crate) branch_ids: Vec<String>,
    pub(crate) prerequisites: Vec<CatalogPrerequisite>,
}

#[derive(Clone)]
pub(crate) struct CatalogPrerequisite {
    pub(crate) kind: PrerequisiteKind,
    pub(crate) branch_id: Option<String>,
    pub(crate) child_ids: Vec<String>,
}

/// A deterministic graph-build failure with authored input context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GraphLoweringError {
    /// A turn contains a request shape outside the chat-message graph seam.
    UnsupportedTurn {
        /// Authored conversation identifier.
        conversation_id: String,
        /// Zero-based turn index.
        turn_index: usize,
        /// Actionable reason.
        reason: String,
    },
    /// A prerequisite has no static graph equivalent.
    UnsupportedPrerequisite {
        /// Authored conversation identifier.
        conversation_id: String,
        /// Zero-based gated turn index.
        turn_index: usize,
        /// Rejected prerequisite kind.
        kind: PrerequisiteKind,
    },
    /// A branch descriptor or reference is inconsistent.
    Branch(String),
    /// A dense handle has the wrong payload kind.
    Payload {
        /// Dense segment handle.
        handle: Handle,
        /// Expected payload description.
        expected: &'static str,
        /// Actual payload kind.
        actual: &'static str,
    },
}

impl Display for GraphLoweringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTurn {
                conversation_id,
                turn_index,
                reason,
            } => write!(
                f,
                "DAG conversation {conversation_id:?} turn {turn_index} cannot lower to chat graph: {reason}"
            ),
            Self::UnsupportedPrerequisite {
                conversation_id,
                turn_index,
                kind,
            } => write!(
                f,
                "DAG conversation {conversation_id:?} turn {turn_index} uses unsupported prerequisite {kind:?}"
            ),
            Self::Branch(message) => write!(f, "invalid authored DAG for graph: {message}"),
            Self::Payload {
                handle,
                expected,
                actual,
            } => write!(
                f,
                "segment handle {handle} contains {actual}, expected {expected} during graph lowering"
            ),
        }
    }
}

impl Error for GraphLoweringError {}

#[derive(Debug, Clone)]
enum EntryTrigger {
    Start,
    After(String),
}

#[derive(Debug, Clone)]
struct ConversationExpansion {
    terminal_channel: String,
}

#[derive(Debug, Clone)]
struct BranchExpansion {
    mode: ConversationBranchMode,
    child_terminals: Vec<(String, String)>,
}

/// Lineage a post-turn branch child inherits from its parent conversation.
#[derive(Debug, Clone)]
struct ParentLink {
    /// Parent expansion's session identity (the child's `parent_correlation_id`).
    session: String,
    /// Parent's effective lineage root, inherited unchanged.
    root: String,
    /// Entry branch mode: FORK children inherit the parent's Responses
    /// continuation state; SPAWN children start fresh.
    mode: ConversationBranchMode,
}

/// Oracle branch lineage stamped onto
/// every lowered node: the per-expansion session identity plus the parent/root
/// linkage the runtime mints into per-branch `x_correlation_id`s.
#[derive(Debug, Clone)]
struct Lineage {
    /// This expansion's unique session identity: the conversation id, or
    /// `id#occurrence` when one conversation is expanded more than once.
    session: String,
    /// Parent session identity for post-turn branches; `None` for the root
    /// conversation and pre-session SPAWN children (the oracle omits
    /// `parent_correlation_id` for both).
    parent: Option<String>,
    /// Effective lineage root: the root conversation's session for the main
    /// tree; a pre-session SPAWN child's own session for its subtree (oracle
    /// `effective_root_correlation_id`).
    root: String,
    /// Oracle `agent_depth`: 0 for the root conversation, parent depth + 1
    /// otherwise (pre-session children are depth 1).
    depth: u64,
    /// Entered via a FORK branch: the child inherits the parent's Responses
    /// continuation state (oracle `seed_from_parent`); SPAWN children and the
    /// root start fresh.
    entered_via_fork: bool,
}

/// Placement context for one allocated turn node: which conversation and turn
/// produced it, which occurrence of the conversation it belongs to, and its
/// oracle branch lineage.
#[derive(Clone, Copy)]
struct NodeContext<'a> {
    conversation: &'a CatalogConversation,
    occurrence: u64,
    turn_index: usize,
    turn: &'a CatalogTurn,
    lineage: &'a Lineage,
    /// The messages this turn adds to its history: its authored messages, or
    /// under `message_array_without_responses` its snapshot's extension of
    /// the previous turn's snapshot.
    messages: &'a [Handle],
    /// The turn's effective `tools`: its own, or under
    /// `deltas_with_responses` the most recent on its accumulated history.
    tools: Option<Handle>,
    /// The turn's effective `raw_system`, resolved like `tools`.
    raw_system: Option<Handle>,
    /// The request's authored input length: the static prompt's message
    /// tokens plus its effective tools' tokens. Live replies spliced under
    /// `deltas_without_responses` are added by the runtime at dispatch
    /// ([`aiperf_core::model::graph::input::INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA`]).
    input_tokens: Option<u64>,
}

/// What a FORK child inherits from its parent at the forking turn: the
/// parent's history program and the request fields that follow the history
/// (oracle `seed_from_parent`, `_latest_turn_attr`). A root and a SPAWN child
/// start from [`ForkSeed::EMPTY`].
#[derive(Clone, Copy)]
struct ForkSeed {
    program: ProgramId,
    /// Authored message tokens in `program`, excluding tools and live splices.
    /// `None` is inherited so an unmeasurable ancestor cannot become a partial
    /// measurement in the child.
    history_tokens: Option<u64>,
    tools: Option<Handle>,
    tool_tokens: u64,
    raw_system: Option<Handle>,
}

impl ForkSeed {
    const EMPTY: Self = Self {
        program: ProgramId::EMPTY,
        history_tokens: Some(0),
        tools: None,
        tool_tokens: 0,
        raw_system: None,
    };
}

use active_path::ActivePath;

/// The chain of conversations currently being expanded, and its
/// work-counting element type.
///
/// The type lives in its own module so the lowering cannot reach its fields.
/// That is deliberate and load-bearing: an accessor-level tally only counts
/// calls that go *through* the accessor, so a caller that writes
/// `self.active_path.ordered.iter().any(..)` would perform the same quadratic
/// scan while recording a single lookup. Field privacy makes that form
/// uncompilable outside this module, which leaves [`ActivePath::iter`] (one
/// tally per element yielded) as the only element-wise access.
///
/// Privacy alone still leaves the module itself able to scan `ordered`, so the
/// element type carries the second half of the guard: `ActivePathId` tallies
/// every comparison against a conversation id **that goes through
/// `PartialEq<str>` or `PartialEq<String>`**, wherever the comparison is
/// written.
///
/// This is not a blanket "every scan inside this module is counted", and the
/// guard is deliberately claimed only for the two forms it was written
/// against. Two scans inside this module are **not** counted:
///
/// - comparing through a `&str` obtained without `ActivePathId`, such as
///   `entry.as_str() == id`;
/// - comparing two owned `ActivePathId`s via `PartialEq<Self>`, such as
///   `candidate == &ActivePathId(id.to_owned())`, which records one probe per
///   call while performing quadratic comparisons.
///
/// Both are confined to this module and neither is reachable from a call site.
/// A deliberate re-widening of the fields (`pub(super) ordered`) would restore
/// call-site access, which is a visible encapsulation change rather than an
/// accidental rewrite. No runtime counter can see a re-widening, so review is
/// the guard for that one.
mod active_path {
    use std::borrow::Borrow;
    use std::collections::HashSet;
    use std::hash::{Hash, Hasher};

    /// The chain of conversations currently being expanded.
    ///
    /// `ordered` preserves the path order the cycle diagnostic prints and that
    /// `agent_depth` measures; `ids` answers the per-expansion cycle witness in
    /// constant time. Both accessors tally the candidates they examine, so the
    /// tally measures work rather than calls: [`Self::contains`] examines one
    /// candidate, [`Self::iter`] examines one per element yielded.
    pub(super) struct ActivePath {
        ordered: Vec<ActivePathId>,
        ids: HashSet<ActivePathId>,
    }

    impl ActivePath {
        pub(super) fn new() -> Self {
            Self {
                ordered: Vec::new(),
                ids: HashSet::new(),
            }
        }

        /// Push a conversation onto the path.
        pub(super) fn push(&mut self, id: String) {
            self.ids.insert(ActivePathId(id.clone()));
            self.ordered.push(ActivePathId(id));
        }

        /// Pop the most recently pushed conversation.
        pub(super) fn pop(&mut self) {
            if let Some(id) = self.ordered.pop() {
                self.ids.remove(&id);
            }
        }

        /// Is `id` already on the active expansion path?
        ///
        /// The set answers this with a single candidate examination, so the
        /// witness costs one per expansion instead of one per ancestor.
        pub(super) fn contains(&self, id: &str) -> bool {
            #[cfg(test)]
            super::tally_active_path_candidate();
            self.ids.contains(id)
        }

        /// Walk the path in order, tallying one candidate examination per
        /// element yielded.
        ///
        /// The cycle witness must not answer membership this way: it is
        /// `O(depth)` per expansion and `O(depth^2)` over a nested fork chain.
        /// The tally makes that regression observable — a caller that
        /// reintroduces the scan raises the count instead of passing as a single
        /// lookup.
        pub(super) fn iter(&self) -> impl Iterator<Item = &str> {
            self.ordered.iter().map(ActivePathId::as_str).inspect(|_| {
                #[cfg(test)]
                super::tally_active_path_candidate();
            })
        }

        /// Number of conversations on the path.
        pub(super) fn len(&self) -> usize {
            self.ordered.len()
        }
    }

    /// One conversation id on the active expansion path.
    ///
    /// Comparing a path entry with a conversation id is the operation that was
    /// quadratic, so the comparison — not the call that reaches it — is what
    /// tallies. Every `PartialEq` against a `&str` or a `String` counts one
    /// candidate examination, which means a `Vec` scan is counted even when it
    /// is written inside this module, where `ordered` is reachable.
    ///
    /// The tally is `#[cfg(test)]`, so the production comparison is the plain
    /// `String` comparison it replaces.
    pub(super) struct ActivePathId(String);

    impl ActivePathId {
        fn as_str(&self) -> &str {
            &self.0
        }
    }

    impl PartialEq for ActivePathId {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    impl Eq for ActivePathId {}

    impl Hash for ActivePathId {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.0.hash(state);
        }
    }

    // `HashSet<ActivePathId>::contains::<str>` hashes and compares the borrowed
    // `str`, so the set-backed witness stays a single hash lookup rather than an
    // element-wise comparison. `String` and `str` hash identically, so the
    // borrowed lookup agrees with the owned `Hash` impl above.
    impl Borrow<str> for ActivePathId {
        fn borrow(&self) -> &str {
            &self.0
        }
    }

    impl PartialEq<str> for ActivePathId {
        fn eq(&self, other: &str) -> bool {
            #[cfg(test)]
            super::tally_active_path_candidate();
            self.0 == other
        }
    }

    impl PartialEq<String> for ActivePathId {
        fn eq(&self, other: &String) -> bool {
            #[cfg(test)]
            super::tally_active_path_candidate();
            self.0 == *other
        }
    }

    #[cfg(test)]
    mod tests {
        use super::ActivePath;

        fn probes() -> usize {
            super::super::ACTIVE_PATH_PROBES.with(std::cell::Cell::get)
        }

        fn reset_probes() {
            super::super::ACTIVE_PATH_PROBES.with(|probes| probes.set(0));
        }

        /// Negative control for the bypass that rewrote `contains` as a raw
        /// scan of `ordered`.
        ///
        /// That rewrite is written *inside* this module, where `ordered` is
        /// reachable, so field privacy cannot reject it — this test performs
        /// exactly that form and requires the tally to count every comparison.
        /// It fails if the element type's `PartialEq` stops tallying, which is
        /// the only thing standing between the module and an uncounted scan.
        #[test]
        fn raw_ordered_scan_is_tallied_by_the_comparison() {
            const DEPTH: usize = 60;
            let mut path = ActivePath::new();
            for index in 0..DEPTH {
                path.push(format!("conversation-{index}"));
            }

            reset_probes();
            // The counterexample verbatim: no accessor, no set, one comparison
            // per element.
            let found = path.ordered.iter().any(|candidate| candidate == "absent");
            let examined = probes();

            assert!(!found, "the absent id must not be on the path");
            assert_eq!(
                examined, DEPTH,
                "a raw `ordered` scan must tally one candidate per element, not \
                 one per call"
            );
        }

        /// The set-backed witness must stay a single candidate examination even
        /// though the element type also tallies comparisons.
        #[test]
        fn set_backed_contains_tallies_exactly_one_candidate() {
            let mut path = ActivePath::new();
            for index in 0..60 {
                path.push(format!("conversation-{index}"));
            }

            reset_probes();
            assert!(path.contains("conversation-59"));
            assert_eq!(
                probes(),
                1,
                "a set-backed membership test must tally one candidate"
            );
        }
    }
}

struct GraphBuilder<'a> {
    catalog: &'a GraphCatalog,
    graph: GraphRecord,
    programs: ProgramBuilder,
    channel_keys: ChannelKeyBuilder,
    next_node: u64,
    next_occurrence: u64,
    active_path: ActivePath,
    /// Conversation ids already expanded once; a repeated expansion (a diamond
    /// branch reference) takes an occurrence-suffixed lineage session so its
    /// records never share a branch identity with the first expansion.
    seen_conversations: HashSet<String>,
}

impl<'a> GraphBuilder<'a> {
    fn new(catalog: &'a GraphCatalog) -> Self {
        Self {
            catalog,
            graph: GraphRecord {
                version: Some(LOWERING_VERSION.to_string()),
                ..GraphRecord::default()
            },
            programs: ProgramBuilder::new(),
            channel_keys: ChannelKeyBuilder::default(),
            next_node: 0,
            next_occurrence: 0,
            active_path: ActivePath::new(),
            seen_conversations: HashSet::new(),
        }
    }

    fn lower_root(mut self, root: &CatalogConversation) -> Result<GraphRecord, GraphLoweringError> {
        self.graph.system = Some(root.id.clone());
        self.expand_conversation(root, ForkSeed::EMPTY, EntryTrigger::Start, true, None)?;
        self.attach_terminal_edges();
        self.graph.programs = self.programs.finish();
        self.graph.program_channels = Arc::new(self.channel_keys.finish());
        for (node_id, node) in self.graph.nodes.iter() {
            if let Some(node) = node.as_llm() {
                aiperf_core::model::graph::validate::validate_current_turn_messages(
                    node,
                    &self.graph.programs,
                    self.catalog.segments.as_ref(),
                )
                .map_err(|error| {
                    GraphLoweringError::Branch(format!("node {node_id:?}: {error}"))
                })?;
            }
        }
        Ok(self.graph)
    }

    fn expand_conversation(
        &mut self,
        conversation: &CatalogConversation,
        seed: ForkSeed,
        trigger: EntryTrigger,
        root_instance: bool,
        parent_link: Option<ParentLink>,
    ) -> Result<ConversationExpansion, GraphLoweringError> {
        if self.active_path.contains(&conversation.id) {
            let mut cycle = self.active_path.iter().collect::<Vec<_>>();
            cycle.push(conversation.id.as_str());
            return Err(GraphLoweringError::Branch(format!(
                "cycle reached while expanding {}",
                cycle.join(" -> ")
            )));
        }
        self.active_path.push(conversation.id.clone());
        let result =
            self.expand_conversation_inner(conversation, seed, trigger, root_instance, parent_link);
        self.active_path.pop();
        result
    }

    fn expand_conversation_inner(
        &mut self,
        conversation: &CatalogConversation,
        seed: ForkSeed,
        trigger: EntryTrigger,
        root_instance: bool,
        parent_link: Option<ParentLink>,
    ) -> Result<ConversationExpansion, GraphLoweringError> {
        // How a turn's history is built:
        // - `deltas_without_responses` splices each turn's live reply into the
        //   history after it;
        // - `deltas_with_responses` accumulates the authored turns, recorded
        //   assistant replies included, as static prompt items — the
        //   cumulative recorded prompt WEKA trie lowering builds — so the live
        //   reply is measured and discarded, and a turn reached mid-session
        //   already carries every earlier authored turn;
        // - `message_array_with_responses` sends each turn's authored array
        //   alone after the conversation context.
        // - `message_array_without_responses` turns carry cumulative snapshots:
        //   each must extend the previous turn's snapshot, and only that
        //   extension is appended after the previous turn's spliced live reply
        //   (the linear engine's snapshot split, `ConversationSelection`
        //   snapshot offsets and `endpoint_turns`), so the history then grows
        //   exactly as under `deltas_without_responses`.
        let mode = conversation.context_mode;
        let is_snapshot = mode == ConversationContextMode::MessageArrayWithoutResponses;
        let splices_live_replies =
            mode == ConversationContextMode::DeltasWithoutResponses || is_snapshot;
        let is_message_array = mode == ConversationContextMode::MessageArrayWithResponses;
        // Delta histories carry `tools` and `raw_system` forward from the most
        // recent turn that authors them, into FORK children too (oracle
        // `BaseEndpoint._latest_turn_attr` over the accumulated `turn_list`);
        // a message-array turn, snapshot or not, applies its own (the linear
        // engine's non-cumulative selection).
        let follows_history = !is_message_array && !is_snapshot;
        if (is_message_array || is_snapshot) && seed.program != ProgramId::EMPTY {
            return Err(GraphLoweringError::Branch(format!(
                "conversation {:?} is a FORK target with context_mode {}, whose turns \
                 carry their own complete history",
                conversation.id,
                mode.wire_name()
            )));
        }
        if conversation.turns.is_empty() {
            return Err(GraphLoweringError::Branch(format!(
                "conversation {:?} has no turns",
                conversation.id
            )));
        }

        let occurrence = self.next_occurrence;
        self.next_occurrence = self.next_occurrence.saturating_add(1);
        // Oracle lineage: a repeated expansion of one conversation (a diamond
        // branch reference) is a distinct session, so suffix its occurrence.
        // The suffix is the builder-global `next_occurrence` counter: it
        // increments at every conversation expansion, so the second expansion
        // of `foo` is `foo#<n>` where `<n>` counts all expansions so far, not
        // necessarily `#1`.
        // Documented assumption (deliberately not a runtime guard):
        // catalog conversation ids never embed a literal `#<n>` suffix, so a
        // conversation literally named `foo#1` cannot collide with an
        // occurrence-suffixed expansion of `foo`. Catalog ids are
        // user-authored dataset `session_id`s from the input dag.jsonl
        // (`input.rs`), where such names do not occur; a guard would be
        // disproportionate for this collision class.
        let session = if self.seen_conversations.insert(conversation.id.clone()) {
            conversation.id.clone()
        } else {
            format!("{}#{occurrence}", conversation.id)
        };
        let lineage = Lineage {
            depth: (self.active_path.len() as u64).saturating_sub(1),
            root: parent_link
                .as_ref()
                .map_or_else(|| session.clone(), |link| link.root.clone()),
            entered_via_fork: parent_link
                .as_ref()
                .is_some_and(|link| link.mode == ConversationBranchMode::Fork),
            parent: parent_link.map(|link| link.session),
            session,
        };
        let branches = conversation
            .branches
            .iter()
            .map(|branch| (branch.id.as_str(), branch))
            .collect::<HashMap<_, _>>();
        let mut expanded_branches = HashMap::<String, BranchExpansion>::new();

        // Pre-session SPAWN entries precede root turn zero; insertion order
        // preserves deterministic same-instant execution.
        for branch_id in &conversation.turns[0].branch_ids {
            let branch = branches.get(branch_id.as_str()).ok_or_else(|| {
                GraphLoweringError::Branch(format!(
                    "conversation {:?} turn 0 references unknown branch {:?}",
                    conversation.id, branch_id
                ))
            })?;
            if branch.dispatch_timing != DispatchTiming::Pre {
                continue;
            }
            if !root_instance || branch.mode != ConversationBranchMode::Spawn {
                return Err(GraphLoweringError::Branch(format!(
                    "pre-session branch {:?} must be a SPAWN attached to a sampleable root",
                    branch.id
                )));
            }
            let expansion =
                self.expand_branch(branch, ForkSeed::EMPTY, EntryTrigger::Start, &lineage)?;
            expanded_branches.insert(branch.id.clone(), expansion);
        }

        let mut context = seed.program;
        let mut history_tokens = seed.history_tokens;
        if context == ProgramId::EMPTY {
            let mut items = Vec::new();
            self.append_conversation_context(conversation, &mut items)?;
            context = self
                .programs
                .node(None, &items, 0, 0, self.catalog.segments.as_ref())
                .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
            history_tokens = Some(
                self.programs
                    .arena()
                    .node(context)
                    .map_err(|error| GraphLoweringError::Branch(error.to_string()))?
                    .counts
                    .tokens,
            );
        }
        // A message-array turn extends the conversation context alone.
        let base = context;
        let base_tokens = history_tokens;
        let (mut tools, mut tool_tokens, mut raw_system) = if follows_history {
            (seed.tools, seed.tool_tokens, seed.raw_system)
        } else {
            (None, 0, None)
        };
        let mut previous_node = None::<String>;
        let mut terminal_channel = None::<String>;
        // The previous snapshot (`message_array_without_responses`) and its
        // authored token count.
        let mut snapshot: &[Handle] = &[];
        let mut snapshot_tokens = Some(0_u64);

        for (turn_index, turn) in conversation.turns.iter().enumerate() {
            if is_message_array {
                context = base;
                history_tokens = base_tokens;
            }
            let (messages, added_tokens) = if turn.no_request.is_some() {
                (&[][..], Some(0))
            } else if is_snapshot {
                let extension =
                    self.snapshot_extension(conversation, turn_index, snapshot, turn)?;
                let added = turn
                    .input_tokens
                    .zip(snapshot_tokens)
                    .map(|(current, previous)| current.saturating_sub(previous));
                snapshot = &turn.messages;
                snapshot_tokens = turn.input_tokens;
                (extension, added)
            } else {
                (turn.messages.as_slice(), turn.input_tokens)
            };
            // Snapshot counts describe the complete current array, not merely
            // its extension. That keeps a measurable current snapshot measurable
            // when its predecessor was textless and had no count to subtract.
            // Delta histories instead accumulate optionality: one textless turn
            // makes the rest of that history, including FORK children, unknown.
            let authored_history_tokens = if is_snapshot {
                base_tokens
                    .zip(turn.input_tokens)
                    .map(|(base, current)| base.saturating_add(current))
            } else {
                history_tokens
                    .zip(added_tokens)
                    .map(|(history, added)| history.saturating_add(added))
            };
            if !follows_history || turn.tools.is_some() {
                tools = turn.tools;
                tool_tokens = turn.tool_tokens;
            }
            if !follows_history || turn.raw_system.is_some() {
                raw_system = turn.raw_system;
            }
            let mut items = Vec::new();
            if turn.no_request.is_none() {
                self.append_turn_items(conversation, turn_index, turn, messages, &mut items)?;
                if items.is_empty() && context == ProgramId::EMPTY {
                    return Err(GraphLoweringError::UnsupportedTurn {
                        conversation_id: conversation.id.clone(),
                        turn_index,
                        reason: "turn materializes no messages".into(),
                    });
                }
            }
            let program = if turn.no_request.is_some() {
                context
            } else {
                self.programs
                    .node(
                        Some(context),
                        &items,
                        added_tokens.unwrap_or_default(),
                        0,
                        self.catalog.segments.as_ref(),
                    )
                    .map_err(|error| GraphLoweringError::Branch(error.to_string()))?
            };
            // The request's authored length is the optional static-history
            // measurement plus the effective tools'. A spliced live reply counts
            // nothing here; the runtime adds its captured count at dispatch.
            let input_tokens =
                authored_history_tokens.map(|history| history.saturating_add(tool_tokens));
            let output = if turn.no_request.is_some() {
                self.allocate_control_channel()
            } else {
                self.allocate_channel()
            };
            let node_id = self.allocate_node(
                &NodeContext {
                    conversation,
                    occurrence,
                    turn_index,
                    turn,
                    lineage: &lineage,
                    messages,
                    tools,
                    raw_system,
                    input_tokens,
                },
                program,
                output.clone(),
            )?;
            self.add_prerequisites(conversation, turn_index, turn, &expanded_branches, &node_id)?;

            let delay_us = millis_to_micros(turn.delay_ms).ok_or_else(|| {
                GraphLoweringError::UnsupportedTurn {
                    conversation_id: conversation.id.clone(),
                    turn_index,
                    reason: "delay_ms is non-finite or outside graph time range".into(),
                }
            })?;
            match previous_node.as_ref() {
                Some(previous) => self.graph.edges.push(StaticEdge {
                    source: previous.clone(),
                    target: node_id.clone(),
                    delay_after_predecessor_us: nonzero(delay_us),
                    min_start_delay_us: None,
                    delay_after_predecessor_start_us: None,
                    delay_after_predecessor_first_token_us: None,
                }),
                None => self.add_entry_edge(&trigger, &node_id, delay_us),
            }

            // Only a live-reply mode reads the reply channel back; the
            // recorded-response modes keep it for readiness and joins alone.
            let after = if turn.no_request.is_some() {
                program
            } else if splices_live_replies {
                let key = self
                    .channel_keys
                    .intern(&output)
                    .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
                self.programs
                    .node(
                        Some(program),
                        &[PromptItem::Splice(key)],
                        0,
                        0,
                        self.catalog.segments.as_ref(),
                    )
                    .map_err(|error| GraphLoweringError::Branch(error.to_string()))?
            } else {
                program
            };

            for branch_id in &turn.branch_ids {
                let branch = branches.get(branch_id.as_str()).ok_or_else(|| {
                    GraphLoweringError::Branch(format!(
                        "conversation {:?} turn {turn_index} references unknown branch {:?}",
                        conversation.id, branch_id
                    ))
                })?;
                if branch.dispatch_timing == DispatchTiming::Pre {
                    if turn_index != 0 {
                        return Err(GraphLoweringError::Branch(format!(
                            "pre-session branch {:?} is attached after turn 0",
                            branch.id
                        )));
                    }
                    continue;
                }
                if branch.mode == ConversationBranchMode::Fork
                    && !branch.background
                    && turn_index + 1 != conversation.turns.len()
                {
                    return Err(GraphLoweringError::Branch(format!(
                        "foreground FORK {:?} is attached before the terminal parent turn",
                        branch.id
                    )));
                }
                let inherited = match branch.mode {
                    ConversationBranchMode::Fork => ForkSeed {
                        program: after,
                        history_tokens: authored_history_tokens,
                        tools,
                        tool_tokens,
                        raw_system,
                    },
                    ConversationBranchMode::Spawn => ForkSeed::EMPTY,
                };
                let expansion = self.expand_branch(
                    branch,
                    inherited,
                    EntryTrigger::After(node_id.clone()),
                    &lineage,
                )?;
                expanded_branches.insert(branch.id.clone(), expansion);
            }

            context = after;
            history_tokens = authored_history_tokens;
            previous_node = Some(node_id);
            terminal_channel = Some(output);
        }

        Ok(ConversationExpansion {
            terminal_channel: terminal_channel.ok_or_else(|| {
                GraphLoweringError::Branch(format!(
                    "conversation {:?} has no turns to lower",
                    conversation.id
                ))
            })?,
        })
    }

    fn expand_branch(
        &mut self,
        branch: &CatalogBranch,
        inherited: ForkSeed,
        trigger: EntryTrigger,
        parent_lineage: &Lineage,
    ) -> Result<BranchExpansion, GraphLoweringError> {
        // Pre-session SPAWN children are self-rooted with no parent link
        // (oracle `start_pre_session_child`); post-turn children link to the
        // parent conversation they dispatch from.
        let parent_link = match branch.dispatch_timing {
            DispatchTiming::Pre => None,
            DispatchTiming::Post => Some(ParentLink {
                session: parent_lineage.session.clone(),
                root: parent_lineage.root.clone(),
                mode: branch.mode,
            }),
        };
        let mut child_terminals = Vec::with_capacity(branch.children.len());
        for child_id in &branch.children {
            let child = self.catalog.conversations.get(child_id).ok_or_else(|| {
                GraphLoweringError::Branch(format!(
                    "branch {:?} cannot resolve child {:?}",
                    branch.id, child_id
                ))
            })?;
            let expansion = self.expand_conversation(
                child,
                inherited,
                trigger.clone(),
                false,
                parent_link.clone(),
            )?;
            child_terminals.push((child_id.clone(), expansion.terminal_channel));
        }
        Ok(BranchExpansion {
            mode: branch.mode,
            child_terminals,
        })
    }

    fn append_conversation_context(
        &self,
        conversation: &CatalogConversation,
        items: &mut Vec<PromptItem>,
    ) -> Result<(), GraphLoweringError> {
        for handle in [conversation.system, conversation.user_context]
            .into_iter()
            .flatten()
        {
            match self
                .catalog
                .segments
                .required_node(handle)
                .map_err(|error| {
                    GraphLoweringError::Branch(format!(
                        "conversation {:?} context handle {handle}: {error}",
                        conversation.id
                    ))
                })?
                .kind()
            {
                ContentKind::Message => items.push(PromptItem::Seg(
                    (self.catalog.segments.as_ref())
                        .view(handle)
                        .map_err(|error| GraphLoweringError::Branch(error.to_string()))?,
                )),
                payload => {
                    return Err(GraphLoweringError::Payload {
                        handle,
                        expected: "message or text-only context",
                        actual: payload.kind_name(),
                    });
                }
            }
        }
        Ok(())
    }

    /// The messages `turn`'s snapshot adds to `previous`, which it must
    /// extend message for message (compared as JSON values, as the linear
    /// engine compares resolved snapshot pieces).
    fn snapshot_extension<'t>(
        &self,
        conversation: &CatalogConversation,
        turn_index: usize,
        previous: &[Handle],
        turn: &'t CatalogTurn,
    ) -> Result<&'t [Handle], GraphLoweringError> {
        let value = |handle: Handle| -> Result<serde_json::Value, GraphLoweringError> {
            let segments = self.catalog.segments.as_ref();
            let bytes = segments
                .view(handle)
                .and_then(|view| segments.bytes(view))
                .map_err(|error| GraphLoweringError::Branch(error.to_string()))?;
            serde_json::from_slice(bytes)
                .map_err(|error| GraphLoweringError::Branch(error.to_string()))
        };
        let mut extends = turn.messages.len() >= previous.len();
        for (current, prior) in turn.messages.iter().zip(previous) {
            if !extends {
                break;
            }
            extends = current == prior || value(*current)? == value(*prior)?;
        }
        if !extends {
            return Err(GraphLoweringError::Branch(format!(
                "conversation {:?} turn {turn_index} is not a prefix-extending message-array snapshot",
                conversation.id
            )));
        }
        Ok(&turn.messages[previous.len()..])
    }

    fn append_turn_items(
        &self,
        conversation: &CatalogConversation,
        turn_index: usize,
        turn: &CatalogTurn,
        messages: &[Handle],
        items: &mut Vec<PromptItem>,
    ) -> Result<(), GraphLoweringError> {
        if turn.raw_payload {
            return Err(GraphLoweringError::UnsupportedTurn {
                conversation_id: conversation.id.clone(),
                turn_index,
                reason: "raw_payload bypasses chat-message materialization".into(),
            });
        }
        for handle in messages {
            let payload = self
                .catalog
                .segments
                .required_node(*handle)
                .map_err(|error| {
                    GraphLoweringError::Branch(format!(
                        "conversation {:?} turn {turn_index} message handle {handle}: {error}",
                        conversation.id
                    ))
                })?;
            if !matches!(payload.kind(), ContentKind::Message) {
                return Err(GraphLoweringError::Payload {
                    handle: *handle,
                    expected: "message",
                    actual: payload.kind_name(),
                });
            }
            items.push(PromptItem::Seg(
                (self.catalog.segments.as_ref())
                    .view(*handle)
                    .map_err(|error| GraphLoweringError::Branch(error.to_string()))?,
            ));
        }
        Ok(())
    }

    fn allocate_channel(&mut self) -> String {
        let channel = format!("reply_{:08}", self.next_node);
        Arc::make_mut(&mut self.graph.state).insert(
            channel.clone(),
            ChannelSpec {
                channel_type: ChannelType::Messages,
                reducer: ReducerName::AddMessages,
                unused_output: false,
            },
        );
        channel
    }

    fn allocate_control_channel(&mut self) -> String {
        let channel = format!("control_{:08}", self.next_node);
        Arc::make_mut(&mut self.graph.state).insert(
            channel.clone(),
            ChannelSpec {
                channel_type: ChannelType::Text,
                reducer: ReducerName::Overwrite,
                unused_output: false,
            },
        );
        channel
    }

    /// Node ids are zero-padded allocation ordinals in this depth-first walk's
    /// order; the AgentPerf v2 loop orders sibling primers by them
    /// (`crate::graph::loop_plan::boundary_primers`).
    fn allocate_node(
        &mut self,
        context: &NodeContext<'_>,
        program: ProgramId,
        output: String,
    ) -> Result<String, GraphLoweringError> {
        let NodeContext {
            conversation,
            occurrence,
            turn_index,
            turn,
            lineage,
            messages,
            tools,
            raw_system,
            input_tokens,
        } = *context;
        let node_id = format!("n{:08}", self.next_node);
        self.next_node = self.next_node.saturating_add(1);
        let mut metadata = BTreeMap::new();
        metadata.insert(
            "conversation_id".into(),
            serde_json::Value::String(conversation.id.clone()),
        );
        metadata.insert("turn_index".into(), serde_json::Value::from(turn_index));
        metadata.insert("occurrence".into(), serde_json::Value::from(occurrence));
        metadata.insert("agent_depth".into(), serde_json::Value::from(lineage.depth));
        if let Some(timestamp) = turn.recorded_timestamp_ms {
            metadata.insert(
                aiperf_core::model::graph::input::TURN_TIMESTAMP_METADATA.into(),
                serde_json::Value::from(timestamp),
            );
        }
        metadata.insert(
            "lineage_session".into(),
            serde_json::Value::String(lineage.session.clone()),
        );
        metadata.insert(
            "lineage_root".into(),
            serde_json::Value::String(lineage.root.clone()),
        );
        if let Some(parent) = &lineage.parent {
            metadata.insert(
                "lineage_parent".into(),
                serde_json::Value::String(parent.clone()),
            );
        }
        if lineage.entered_via_fork {
            // Only FORK branches inherit the parent's Responses continuation
            // state (oracle `seed_from_parent`); the runtime reads this to
            // find the parent branch's chain head.
            metadata.insert(
                "lineage_mode".into(),
                serde_json::Value::String("fork".into()),
            );
        }
        metadata.insert("input_tokens".into(), serde_json::Value::from(input_tokens));
        // Account from the actual prompt, including live splices inherited by a
        // recorded-response FORK child from a live-reply parent. The child's own
        // mode decides only whether it adds another splice after its own reply.
        let has_spliced_replies = self
            .programs
            .arena()
            .splice_keys(program)
            .map_err(|error| GraphLoweringError::Branch(error.to_string()))?
            .next()
            .is_some();
        if has_spliced_replies {
            metadata.insert(
                aiperf_core::model::graph::input::INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA.into(),
                serde_json::Value::Bool(true),
            );
        }
        if matches!(
            conversation.context_mode,
            ConversationContextMode::DeltasWithResponses
                | ConversationContextMode::MessageArrayWithResponses
        ) {
            metadata.insert(
                aiperf_core::model::graph::input::RESPONSE_CHAINING_DISABLED_METADATA.into(),
                serde_json::Value::Bool(true),
            );
        }
        if conversation.context_mode == ConversationContextMode::MessageArrayWithoutResponses {
            metadata.insert(
                aiperf_core::model::graph::input::LIVE_REPLIES_REQUIRED_METADATA.into(),
                serde_json::Value::Bool(true),
            );
        }
        if let Some(model) = &turn.model {
            metadata.insert("model".into(), serde_json::Value::String(model.clone()));
        }
        if let Some(endpoint) = &turn.endpoint {
            metadata.insert(
                "endpoint".into(),
                serde_json::Value::String(endpoint.clone()),
            );
        }
        if let Some(streaming) = turn.streaming {
            metadata.insert("streaming".into(), serde_json::Value::Bool(streaming));
        }
        for (name, handle) in [
            ("tools_handle", tools),
            ("raw_system_handle", raw_system),
            ("extra_body_handle", turn.extra_body),
            ("extra_headers_handle", turn.extra_headers),
            ("request_parameters_handle", turn.request_parameters),
        ] {
            if let Some(handle) = handle {
                metadata.insert(name.into(), serde_json::Value::from(handle.raw()));
            }
        }
        let node = if let Some(control) = turn.no_request {
            ExecutableGraphNode::NoRequest(NoRequestNode {
                output,
                inputs: Vec::new(),
                control,
                metadata,
            })
        } else {
            ExecutableGraphNode::Llm(LlmNode {
                output,
                streaming: turn.streaming.unwrap_or(true),
                inputs: Vec::new(),
                min_start_delay_us: turn.timestamp_ms.map(|milliseconds| milliseconds * 1_000.0),
                max_tokens: turn.max_tokens.map(|tokens| tokens as usize),
                program,
                request: if turn.raw_messages.is_some() {
                    Some(LlmRequestSpec::raw_messages(
                        tools,
                        turn.model.clone(),
                        turn.extra_body,
                    ))
                } else {
                    (tools.is_some() || turn.model.is_some() || turn.extra_body.is_some())
                        .then(|| LlmRequestSpec::new(tools, turn.model.clone(), turn.extra_body))
                },
                recorded_assistant_response: None,
                current_turn_messages: Some(messages.to_vec()),
                metadata,
            })
        };
        Arc::make_mut(&mut self.graph.nodes).insert(node_id.clone(), node);
        Ok(node_id)
    }

    fn add_prerequisites(
        &mut self,
        conversation: &CatalogConversation,
        turn_index: usize,
        turn: &CatalogTurn,
        branches: &HashMap<String, BranchExpansion>,
        node_id: &str,
    ) -> Result<(), GraphLoweringError> {
        let mut required_channels = Vec::new();
        for prerequisite in &turn.prerequisites {
            match prerequisite.kind {
                PrerequisiteKind::SpawnJoin => {
                    let branch_id = prerequisite.branch_id.as_ref().ok_or_else(|| {
                        GraphLoweringError::Branch(format!(
                            "conversation {:?} turn {turn_index} has SPAWN_JOIN without branch_id",
                            conversation.id
                        ))
                    })?;
                    let expansion = branches.get(branch_id.as_str()).ok_or_else(|| {
                        GraphLoweringError::Branch(format!(
                            "conversation {:?} turn {turn_index} joins branch {:?} before it expands",
                            conversation.id, branch_id
                        ))
                    })?;
                    if expansion.mode != ConversationBranchMode::Spawn {
                        return Err(GraphLoweringError::Branch(format!(
                            "conversation {:?} turn {turn_index} SPAWN_JOIN references non-SPAWN branch {:?}",
                            conversation.id, branch_id
                        )));
                    }
                    let selected = select_terminals(
                        &expansion.child_terminals,
                        &prerequisite.child_ids,
                        conversation,
                        turn_index,
                    )?;
                    required_channels.extend(selected);
                }
                PrerequisiteKind::ChildSessionComplete => {
                    for child_id in &prerequisite.child_ids {
                        let mut found = false;
                        for expansion in branches.values() {
                            for (candidate, channel) in &expansion.child_terminals {
                                if candidate == child_id {
                                    required_channels.push(channel.clone());
                                    found = true;
                                }
                            }
                        }
                        if !found {
                            return Err(GraphLoweringError::Branch(format!(
                                "conversation {:?} turn {turn_index} waits for undeclared child {:?}",
                                conversation.id, child_id
                            )));
                        }
                    }
                }
                PrerequisiteKind::Timer
                | PrerequisiteKind::ExternalEvent
                | PrerequisiteKind::Barrier => {
                    return Err(GraphLoweringError::UnsupportedPrerequisite {
                        conversation_id: conversation.id.clone(),
                        turn_index,
                        kind: prerequisite.kind,
                    });
                }
            }
        }
        let mut seen = HashSet::new();
        let inputs = Arc::make_mut(&mut self.graph.nodes)
            .get_mut(node_id)
            .and_then(ExecutableGraphNode::input_requirements_mut)
            .ok_or_else(|| {
                GraphLoweringError::Branch(format!(
                    "conversation {:?} turn {turn_index} has no input-capable node {node_id:?}",
                    conversation.id
                ))
            })?;
        for channel in required_channels {
            if seen.insert(channel.clone()) {
                inputs.push(ChannelRequirement {
                    channel,
                    count: Count::N(1),
                });
            }
        }
        Ok(())
    }

    fn add_entry_edge(&mut self, trigger: &EntryTrigger, node_id: &str, delay_us: f64) {
        let source = match trigger {
            EntryTrigger::Start => START_NODE_ID.to_string(),
            EntryTrigger::After(node) => node.clone(),
        };
        self.graph.edges.push(StaticEdge {
            source,
            target: node_id.to_string(),
            delay_after_predecessor_us: match trigger {
                EntryTrigger::After(_) => nonzero(delay_us),
                EntryTrigger::Start => None,
            },
            min_start_delay_us: match trigger {
                EntryTrigger::Start => nonzero(delay_us),
                EntryTrigger::After(_) => None,
            },
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
    }

    fn attach_terminal_edges(&mut self) {
        let sources = self
            .graph
            .edges
            .iter()
            .filter(|edge| edge.target != END_NODE_ID)
            .map(|edge| edge.source.as_str())
            .collect::<BTreeSet<_>>();
        let terminals = self
            .graph
            .nodes
            .keys()
            .filter(|node| !sources.contains(node.as_str()))
            .cloned()
            .collect::<Vec<_>>();
        for source in terminals {
            self.graph.edges.push(StaticEdge {
                source,
                target: END_NODE_ID.to_string(),
                delay_after_predecessor_us: None,
                min_start_delay_us: None,
                delay_after_predecessor_start_us: None,
                delay_after_predecessor_first_token_us: None,
            });
        }
    }
}

fn select_terminals(
    terminals: &[(String, String)],
    subset: &[String],
    conversation: &CatalogConversation,
    turn_index: usize,
) -> Result<Vec<String>, GraphLoweringError> {
    if subset.is_empty() {
        return Ok(terminals
            .iter()
            .map(|(_, channel)| channel.clone())
            .collect());
    }
    let mut selected = Vec::with_capacity(subset.len());
    for child in subset {
        let Some((_, channel)) = terminals.iter().find(|(candidate, _)| candidate == child) else {
            return Err(GraphLoweringError::Branch(format!(
                "conversation {:?} turn {turn_index} prerequisite selects child {:?} outside its branch",
                conversation.id, child
            )));
        };
        selected.push(channel.clone());
    }
    Ok(selected)
}

fn millis_to_micros(value: Option<f64>) -> Option<f64> {
    let value = value.unwrap_or(0.0);
    (value.is_finite() && value >= 0.0).then_some(value * 1_000.0)
}

fn nonzero(value: f64) -> Option<f64> {
    (value != 0.0).then_some(value)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::dataset::loader::{DatasetSource, LoadConfig};
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use async_trait::async_trait;
    use serde_json::{Value, json};

    use super::*;
    use crate::dataset::graph_input_config::GraphInputConfig;
    use crate::graph::executor::{ExecutorFlags, TraceExecutor};
    use crate::graph::input::compile_dag_jsonl_input;
    use crate::graph::materialize::{PromptMaterializer, SegmentItemsMaterializer};
    use crate::graph::sink::{GraphReply, GraphSink};
    use aiperf_core::clock::driver::Handle as RuntimeHandle;
    use aiperf_core::clock::driver::drive_sim;
    use aiperf_core::clock::sim_clock::SimClock;
    use aiperf_core::model::exchange::wire::OpenAiChatMessage;

    async fn lowered(value: Value) -> LoweredGraphInput {
        let bundle = compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(value)),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap();
        let mut parsed = ParsedGraph::default();
        for program in bundle.programs {
            let plan = program.profiling;
            let graph_name = format!("dag:{}", plan.trace.id);
            parsed.graphs.insert(graph_name.clone(), plan.graph);
            let mut trace = plan.trace;
            trace.graph_ref = Some(graph_name);
            parsed.traces.push(trace);
        }
        LoweredGraphInput {
            parsed,
            segments: bundle.segments,
        }
    }

    fn metadata_node<'a>(
        graph: &'a GraphRecord,
        conversation: &str,
        turn: u64,
    ) -> (&'a str, &'a LlmNode) {
        graph
            .nodes
            .iter()
            .find_map(|(id, node)| {
                let node = node.as_llm()?;
                (node.metadata.get("conversation_id").and_then(Value::as_str) == Some(conversation)
                    && node.metadata.get("turn_index").and_then(Value::as_u64) == Some(turn))
                .then_some((id.as_str(), node))
            })
            .unwrap()
    }

    #[tokio::test]
    async fn current_turn_scope_retains_each_delta_and_fork_without_history() {
        let message = |text: &str| json!({"role":"user","content":text});
        let lowered = lowered(json!([
            {"session_id":"root","turns":[
                {"messages":[message("A")]},
                {"messages":[message("B1"),message("B2")],
                 "forks":[{"child":"left"},{"child":"right"}]}
            ]},
            {"session_id":"left","turns":[{"messages":[message("C")]}]},
            {"session_id":"right","turns":[{"messages":[message("D")]}]}
        ]))
        .await;
        let graph = lowered.parsed.graphs.values().next().unwrap();
        for (conversation, turn, expected) in [
            ("root", 0, vec![message("A")]),
            ("root", 1, vec![message("B1"), message("B2")]),
            ("left", 0, vec![message("C")]),
            ("right", 0, vec![message("D")]),
        ] {
            let (_, node) = metadata_node(graph, conversation, turn);
            let current = node
                .current_turn_messages
                .as_ref()
                .expect("source-owned current scope");
            let actual = current
                .iter()
                .map(|handle| {
                    serde_json::from_slice::<Value>(
                        lowered
                            .segments
                            .bytes(lowered.segments.view(*handle).unwrap())
                            .unwrap(),
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            assert_eq!(actual, expected, "{conversation}/{turn}");
            aiperf_core::model::graph::validate::validate_current_turn_messages(
                node,
                &graph.programs,
                lowered.segments.as_ref(),
            )
            .unwrap();
        }
        let (_, left) = metadata_node(graph, "left", 0);
        assert!(
            left.splice_channels(graph).unwrap().count() >= 2,
            "full inherited history is preserved separately"
        );
        assert_eq!(left.current_turn_messages.as_ref().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn chain_prompts_retain_only_linear_extensions() {
        let turns = (0..256)
            .map(|index| {
                json!({
                    "messages":[{"role":"user","content":format!("turn {index}")}]
                })
            })
            .collect::<Vec<_>>();
        let lowered = lowered(json!([{"session_id":"linear", "turns":turns}])).await;
        let graph = lowered.parsed.graphs.values().next().unwrap();
        assert_eq!(graph.nodes.len(), 256);
        assert!(graph.programs.len() <= 512);
        assert_eq!(graph.programs.item_count(), 512);
        let (_, last) = metadata_node(graph, "linear", 255);
        assert_eq!(
            graph.programs.node(last.program).unwrap().counts.messages,
            256
        );
        assert_eq!(last.splice_channels(graph).unwrap().count(), 255);
    }

    #[tokio::test]
    async fn lowers_pre_spawn_fork_inheritance_and_delayed_join() {
        let lowered = lowered(json!([
            {"session_id":"root","pre_session_spawns":["pre"],"turns":[
                {"messages":[{"role":"system","content":"sys"},{"role":"user","content":"r0"}],
                 "forks":[{"child":"fork","background":true}],
                 "spawns":[{"children":["spawn"],"join_at":2}]},
                {"messages":[{"role":"user","content":"r1"}]},
                {"messages":[{"role":"user","content":"r2"}]}
            ]},
            {"session_id":"fork","turns":[{"messages":[{"role":"user","content":"f0"}]}]},
            {"session_id":"spawn","turns":[{"messages":[{"role":"system","content":"spawn-sys"},{"role":"user","content":"s0"}]}]},
            {"session_id":"pre","turns":[{"messages":[{"role":"system","content":"pre-sys"},{"role":"user","content":"p0"}]}]}
        ]))
        .await;
        let trace = &lowered.parsed.traces[0];
        let graph = &lowered.parsed.graphs[trace.graph_ref.as_ref().unwrap()];
        assert!(aiperf_core::model::graph::validate::validate(graph).is_empty());

        let (root0_id, root0) = metadata_node(graph, "root", 0);
        let (_, root2) = metadata_node(graph, "root", 2);
        let (fork_id, fork0) = metadata_node(graph, "fork", 0);
        let (spawn_id, spawn0) = metadata_node(graph, "spawn", 0);
        let (pre_id, pre0) = metadata_node(graph, "pre", 0);

        // Pre child is inserted as a START entry before the root entry.
        let entries = graph
            .edges
            .iter()
            .filter(|edge| edge.source == START_NODE_ID)
            .map(|edge| edge.target.as_str())
            .collect::<Vec<_>>();
        assert_eq!(entries, vec![pre_id, root0_id]);

        // FORK inherits the parent's complete prompt program including reply;
        // SPAWN and pre-session children start from their own raw-message arrays.
        assert!(
            fork0
                .splice_channels(graph)
                .unwrap()
                .any(|channel| channel == root0.output)
        );
        assert_eq!(spawn0.splice_channels(graph).unwrap().count(), 0);
        assert_eq!(pre0.splice_channels(graph).unwrap().count(), 0);
        assert!(
            graph
                .edges
                .iter()
                .any(|edge| edge.source == root0_id && edge.target == fork_id)
        );
        assert!(
            graph
                .edges
                .iter()
                .any(|edge| edge.source == root0_id && edge.target == spawn_id)
        );

        // Delayed join is attached to root turn 2 and waits on spawn terminal.
        assert_eq!(root2.inputs.len(), 1);
        assert_eq!(root2.inputs[0].channel, spawn0.output);
    }

    #[tokio::test]
    async fn orchestrator_spine_lowers_to_zero_cost_control_gates_and_real_joins() {
        let lowered = lowered(json!([
            {
                "session_id":"root",
                "orchestrator":true,
                "rounds":2,
                "spawns":["left","right"],
                "think_time_ms":25.0
            },
            {"session_id":"left","turns":[{"messages":[{"role":"user","content":"L"}]}]},
            {"session_id":"right","turns":[{"messages":[{"role":"user","content":"R"}]}]}
        ]))
        .await;
        let trace = &lowered.parsed.traces[0];
        let graph = &lowered.parsed.graphs[trace.graph_ref.as_ref().unwrap()];
        assert!(aiperf_core::model::graph::validate::validate(graph).is_empty());
        assert_eq!(graph.llm_node_count(), 4);
        assert_eq!(
            graph
                .nodes
                .values()
                .map(ExecutableGraphNode::static_request_count)
                .sum::<u64>(),
            4
        );

        let mut gates = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| match node {
                ExecutableGraphNode::NoRequest(gate) => Some((id, gate)),
                _ => None,
            })
            .collect::<Vec<_>>();
        gates.sort_by_key(|(_, gate)| {
            gate.metadata
                .get("turn_index")
                .and_then(Value::as_u64)
                .unwrap()
        });
        assert_eq!(gates.len(), 3);
        assert!(gates[0].1.control.is_graph_entry);
        assert!(gates[0].1.inputs.is_empty());
        assert_eq!(gates[0].1.control.round_index, Some(0));
        assert_eq!(gates[1].1.control.round_index, Some(1));
        assert!(!gates[1].1.control.is_graph_entry);
        assert!(gates[2].1.control.is_graph_terminal);
        assert!(gates[2].1.control.think_time.is_none());
        assert_eq!(gates[1].1.inputs.len(), 2);
        assert_eq!(gates[2].1.inputs.len(), 2);

        for (_, gate) in &gates {
            let channel = &graph.state[&gate.output];
            assert_eq!(channel.channel_type, ChannelType::Text);
            assert_eq!(channel.reducer, ReducerName::Overwrite);
            assert_eq!(
                gate.metadata.get("conversation_id").and_then(Value::as_str),
                Some("root")
            );
        }
        let joined_channels = gates[1..]
            .iter()
            .flat_map(|(_, gate)| &gate.inputs)
            .map(|requirement| requirement.channel.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        let child_channels = graph
            .nodes
            .values()
            .filter_map(ExecutableGraphNode::as_llm)
            .map(|node| node.output.as_str())
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(joined_channels, child_channels);
        assert!(
            graph
                .edges
                .iter()
                .any(|edge| edge.source == *gates[2].0 && edge.target == END_NODE_ID)
        );
    }

    #[tokio::test]
    async fn stamps_oracle_branch_lineage_metadata() {
        let lowered = lowered(json!([
            {"session_id":"root","pre_session_spawns":["pre"],"turns":[
                {"messages":[{"role":"system","content":"sys"},{"role":"user","content":"r0"}],
                 "forks":[{"child":"fork","background":true}],
                 "spawns":[{"children":["spawn"],"join_at":1}]},
                {"messages":[{"role":"user","content":"r1"}]}
            ]},
            {"session_id":"fork","turns":[{"messages":[{"role":"user","content":"f0"}]}]},
            {"session_id":"spawn","turns":[
                {"messages":[{"role":"user","content":"s0"}]},
                {"messages":[{"role":"user","content":"s1"}]}
            ]},
            {"session_id":"pre","turns":[{"messages":[{"role":"user","content":"p0"}]}]}
        ]))
        .await;
        let trace = &lowered.parsed.traces[0];
        let graph = &lowered.parsed.graphs[trace.graph_ref.as_ref().unwrap()];
        assert!(aiperf_core::model::graph::validate::validate(graph).is_empty());

        fn metadata<'n>(node: &'n LlmNode, key: &str) -> Option<&'n Value> {
            node.metadata.get(key)
        }
        let (_, root0) = metadata_node(graph, "root", 0);
        let (_, fork0) = metadata_node(graph, "fork", 0);
        let (_, spawn0) = metadata_node(graph, "spawn", 0);
        let (_, spawn1) = metadata_node(graph, "spawn", 1);
        let (_, pre0) = metadata_node(graph, "pre", 0);

        // Root conversation: depth 0, self-rooted, parent omitted (oracle
        // `exclude_none` drops `parent_correlation_id` for roots).
        assert_eq!(
            metadata(root0, "agent_depth").and_then(Value::as_u64),
            Some(0)
        );
        assert_eq!(
            metadata(root0, "lineage_session").and_then(Value::as_str),
            Some("root")
        );
        assert_eq!(
            metadata(root0, "lineage_root").and_then(Value::as_str),
            Some("root")
        );
        assert!(!root0.metadata.contains_key("lineage_parent"));

        // Post-turn FORK and SPAWN children: depth 1, parent = root session,
        // root inherited; every turn of a branch shares the one identity.
        for node in [fork0, spawn0, spawn1] {
            assert_eq!(
                metadata(node, "agent_depth").and_then(Value::as_u64),
                Some(1)
            );
            assert_eq!(
                metadata(node, "lineage_root").and_then(Value::as_str),
                Some("root")
            );
            assert_eq!(
                metadata(node, "lineage_parent").and_then(Value::as_str),
                Some("root")
            );
        }
        assert_eq!(
            metadata(fork0, "lineage_session").and_then(Value::as_str),
            Some("fork")
        );
        for node in [spawn0, spawn1] {
            assert_eq!(
                metadata(node, "lineage_session").and_then(Value::as_str),
                Some("spawn")
            );
        }

        // Pre-session SPAWN child: depth 1, self-rooted, parent omitted
        // (oracle `start_pre_session_child`).
        assert_eq!(
            metadata(pre0, "agent_depth").and_then(Value::as_u64),
            Some(1)
        );
        assert_eq!(
            metadata(pre0, "lineage_session").and_then(Value::as_str),
            Some("pre")
        );
        assert_eq!(
            metadata(pre0, "lineage_root").and_then(Value::as_str),
            Some("pre")
        );
        assert!(!pre0.metadata.contains_key("lineage_parent"));

        // Only FORK-entered branches carry `lineage_mode: "fork"` —
        // the runtime reads it to inherit the parent's Responses continuation
        // (oracle `seed_from_parent`); roots and SPAWN children start fresh.
        assert_eq!(
            metadata(fork0, "lineage_mode").and_then(Value::as_str),
            Some("fork")
        );
        for node in [root0, spawn0, spawn1, pre0] {
            assert!(
                !node.metadata.contains_key("lineage_mode"),
                "no fork marker on root/spawn/pre nodes"
            );
        }
    }

    struct RecordingSink {
        order: Rc<RefCell<Vec<String>>>,
        prompts: Rc<RefCell<HashMap<String, Vec<Value>>>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for RecordingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> anyhow::Result<GraphReply<OpenAiChatMessage>> {
            self.order.borrow_mut().push(node_id.to_string());
            self.prompts.borrow_mut().insert(
                node_id.to_string(),
                serde_json::from_slice(&messages.message_array()?)?,
            );
            on_first_token();
            Ok(GraphReply::from_text(format!("reply:{node_id}")))
        }
    }

    #[test]
    fn simclock_executes_join_and_materializes_fork_without_context_leakage() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let lowered = runtime.block_on(lowered(json!([
                {"session_id":"root","turns":[
                    {"messages":[{"role":"user","content":"root"}],"forks":[{"child":"fork","background":true}],"spawns":["spawn"]},
                    {"messages":[{"role":"user","content":"joined"}]}
                ]},
                {"session_id":"fork","turns":[{"messages":[{"role":"user","content":"fork"}]}]},
                {"session_id":"spawn","turns":[{"messages":[{"role":"user","content":"spawn"}]}]}
            ])));
        drop(runtime);
        let trace = lowered.parsed.traces[0].clone();
        let graph = Rc::new(lowered.parsed.resolve_trace_graph(&trace).clone());
        let (root0_id, root0) = metadata_node(&graph, "root", 0);
        let root0_id = root0_id.to_string();
        let root_output = root0.output.clone();
        let (root1_id, _) = metadata_node(&graph, "root", 1);
        let root1_id = root1_id.to_string();
        let (fork_id, _) = metadata_node(&graph, "fork", 0);
        let fork_id = fork_id.to_string();
        let (spawn_id, _) = metadata_node(&graph, "spawn", 0);
        let spawn_id = spawn_id.to_string();
        let order = Rc::new(RefCell::new(Vec::new()));
        let prompts = Rc::new(RefCell::new(HashMap::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(RecordingSink {
            order: order.clone(),
            prompts: prompts.clone(),
        });
        let materializer: Rc<dyn PromptMaterializer> =
            Rc::new(SegmentItemsMaterializer::new(lowered.segments));
        let out = Rc::new(RefCell::new(None));
        let out_slot = out.clone();
        let clock = Rc::new(SimClock::new());
        let outcome = drive_sim(clock, move |handle: RuntimeHandle| async move {
            let exec = TraceExecutor::new(
                graph,
                materializer,
                sink,
                handle.clone(),
                ExecutorFlags::default(),
            )
            .unwrap();
            let context = exec.build_context(trace).unwrap();
            exec.schedule_entries(&context);
            handle.wait_idle().await;
            *out_slot.borrow_mut() = Some(TraceExecutor::<OpenAiChatMessage>::result(&context));
        });
        assert!(!outcome.deadlocked);
        out.borrow_mut().take().unwrap().unwrap();

        let order = order.borrow();
        assert_eq!(order[0], root0_id);
        assert!(
            order.iter().position(|id| id == &root1_id).unwrap()
                > order.iter().position(|id| id == &spawn_id).unwrap()
        );
        let prompts = prompts.borrow();
        let fork_prompt = &prompts[&fork_id];
        assert!(fork_prompt.iter().any(|message| {
            message.get("content").and_then(Value::as_str)
                == Some(format!("reply:{root0_id}").as_str())
        }));
        let spawn_prompt = &prompts[&spawn_id];
        assert!(!spawn_prompt.iter().any(|message| {
            message.get("content").and_then(Value::as_str)
                == Some(format!("reply:{root0_id}").as_str())
        }));
        assert!(prompts[&root1_id].iter().any(|message| {
            message.get("content").and_then(Value::as_str)
                == Some(format!("reply:{root0_id}").as_str())
        }));
        assert_eq!(
            root_output,
            graph_output_for(&prompts, &root0_id, &root_output)
        );
    }

    fn graph_output_for(
        _prompts: &HashMap<String, Vec<Value>>,
        _node_id: &str,
        output: &str,
    ) -> String {
        output.to_string()
    }

    #[tokio::test]
    async fn reused_spawn_template_is_instantiated_once_per_parent_root() {
        let lowered = lowered(json!([
            {"session_id":"a","turns":[{"messages":[{"role":"user","content":"a"}],"spawns":["shared"]}]},
            {"session_id":"b","turns":[{"messages":[{"role":"user","content":"b"}],"spawns":["shared"]}]},
            {"session_id":"shared","turns":[{"messages":[{"role":"user","content":"s"}]}]}
        ]))
        .await;
        assert_eq!(lowered.parsed.traces.len(), 2);
        for trace in &lowered.parsed.traces {
            let graph = lowered.parsed.resolve_trace_graph(trace);
            assert_eq!(
                graph
                    .nodes
                    .values()
                    .filter(|node| {
                        node.metadata()
                            .and_then(|metadata| metadata.get("conversation_id"))
                            .and_then(Value::as_str)
                            == Some("shared")
                    })
                    .count(),
                1
            );
        }
    }

    #[tokio::test]
    async fn three_level_fork_chain_inherits_each_ancestor_reply() {
        let lowered = lowered(json!([
            {"session_id":"root","turns":[
                {"messages":[{"role":"user","content":"root"}],"forks":[{"child":"level-one"}]}
            ]},
            {"session_id":"level-one","turns":[
                {"messages":[{"role":"user","content":"one"}],"forks":[{"child":"level-two"}]}
            ]},
            {"session_id":"level-two","turns":[
                {"messages":[{"role":"user","content":"two"}]}
            ]}
        ]))
        .await;
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0]);
        assert!(aiperf_core::model::graph::validate::validate(graph).is_empty());
        let (root_id, root) = metadata_node(graph, "root", 0);
        let (one_id, one) = metadata_node(graph, "level-one", 0);
        let (two_id, two) = metadata_node(graph, "level-two", 0);

        assert!(
            graph
                .edges
                .iter()
                .any(|edge| { edge.source == root_id && edge.target == one_id })
        );
        assert!(
            graph
                .edges
                .iter()
                .any(|edge| { edge.source == one_id && edge.target == two_id })
        );
        let inherited = two.splice_channels(graph).unwrap().collect::<Vec<_>>();
        assert_eq!(inherited, vec![root.output.as_str(), one.output.as_str()]);
    }

    /// Execute the lowered input's first trace on the sim clock and return
    /// the prompt each node dispatched, keyed by `conversation/turn`. The sink
    /// answers every node with `reply:<node id>`.
    fn executed_prompts(lowered: LoweredGraphInput) -> BTreeMap<String, Vec<Value>> {
        let trace = lowered.parsed.traces[0].clone();
        let graph = Rc::new(lowered.parsed.resolve_trace_graph(&trace).clone());
        let names = graph
            .nodes
            .iter()
            .filter_map(|(id, node)| {
                let metadata = &node.as_llm()?.metadata;
                Some((
                    id.clone(),
                    format!(
                        "{}/{}",
                        metadata.get("conversation_id")?.as_str()?,
                        metadata.get("turn_index")?.as_u64()?
                    ),
                ))
            })
            .collect::<HashMap<_, _>>();
        let prompts = Rc::new(RefCell::new(HashMap::new()));
        let sink: Rc<dyn GraphSink<OpenAiChatMessage>> = Rc::new(RecordingSink {
            order: Rc::new(RefCell::new(Vec::new())),
            prompts: prompts.clone(),
        });
        let materializer: Rc<dyn PromptMaterializer> =
            Rc::new(SegmentItemsMaterializer::new(lowered.segments));
        let out = Rc::new(RefCell::new(None));
        let out_slot = out.clone();
        let outcome = drive_sim(
            Rc::new(SimClock::new()),
            move |handle: RuntimeHandle| async move {
                let exec = TraceExecutor::new(
                    graph,
                    materializer,
                    sink,
                    handle.clone(),
                    ExecutorFlags::default(),
                )
                .unwrap();
                let context = exec.build_context(trace).unwrap();
                exec.schedule_entries(&context);
                handle.wait_idle().await;
                *out_slot.borrow_mut() = Some(TraceExecutor::<OpenAiChatMessage>::result(&context));
            },
        );
        assert!(!outcome.deadlocked);
        out.borrow_mut().take().unwrap().unwrap();
        prompts
            .take()
            .into_iter()
            .map(|(id, prompt)| (names[&id].clone(), prompt))
            .collect()
    }

    fn lowered_blocking(value: Value) -> LoweredGraphInput {
        current_thread_runtime().block_on(lowered(value))
    }

    fn tools_handle(graph: &GraphRecord, conversation: &str, turn: u64) -> Option<u64> {
        metadata_node(graph, conversation, turn)
            .1
            .metadata
            .get("tools_handle")
            .and_then(Value::as_u64)
    }

    fn optional_input_tokens(graph: &GraphRecord, conversation: &str, turn: u64) -> Option<u64> {
        metadata_node(graph, conversation, turn).1.metadata["input_tokens"].as_u64()
    }

    fn input_tokens(graph: &GraphRecord, conversation: &str, turn: u64) -> u64 {
        optional_input_tokens(graph, conversation, turn).expect("authored input length")
    }

    /// `deltas_with_responses`: every request carries the authored turns,
    /// recorded assistant replies included, and never the live reply (oracle
    /// `UserSession.advance_turn`, `should_store_response`). A FORK child
    /// inherits the parent's recorded history and its latest tools.
    #[test]
    fn deltas_with_responses_sends_recorded_history_and_discards_live_replies() {
        let user = |text: &str| json!({"role":"user","content":text});
        let assistant = |text: &str| json!({"role":"assistant","content":text});
        let tools = json!([{"type":"function","function":{"name":"read","parameters":{}}}]);
        let lowered = lowered_blocking(json!([
            {"session_id":"root","context_mode":"deltas_with_responses","turns":[
                {"messages":[user("A")],"tools":tools,"spawns":["helper"]},
                {"messages":[assistant("recorded A"),user("B")],
                 "forks":[{"child":"fork"}]}
            ]},
            {"session_id":"fork","context_mode":"deltas_with_responses","turns":[
                {"messages":[assistant("recorded B"),user("C")]}
            ]},
            {"session_id":"helper","context_mode":"deltas_with_responses","turns":[
                {"messages":[user("H")]},
                {"messages":[assistant("recorded H"),user("H2")]}
            ]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        for node in graph.nodes.values().filter_map(ExecutableGraphNode::as_llm) {
            assert_eq!(
                node.splice_channels(&graph).unwrap().count(),
                0,
                "a recorded-response prompt never reads a live reply channel"
            );
        }
        // `tools` follow the latest value on the accumulated history; the
        // fresh-context SPAWN child starts without them.
        let root_tools = tools_handle(&graph, "root", 0);
        assert!(root_tools.is_some());
        assert_eq!(tools_handle(&graph, "root", 1), root_tools);
        assert_eq!(tools_handle(&graph, "fork", 0), root_tools);
        assert_eq!(tools_handle(&graph, "helper", 1), None);
        // A request's input length is its whole recorded prompt: the history's
        // message tokens plus its effective tools' tokens.
        let tokens = |conversation: &str, turn: u64| input_tokens(&graph, conversation, turn);
        let history = |conversation: &str, turn: u64| {
            let node = metadata_node(&graph, conversation, turn).1;
            graph.programs.node(node.program).unwrap().counts.tokens
        };
        assert!(tokens("root", 0) > history("root", 0), "tools are counted");
        let tool_tokens = tokens("root", 0) - history("root", 0);
        assert_eq!(tokens("root", 1), history("root", 1) + tool_tokens);
        assert!(history("root", 1) > history("root", 0));
        assert_eq!(tokens("fork", 0), history("fork", 0) + tool_tokens);
        assert!(history("fork", 0) > history("root", 1));
        assert_eq!(tokens("helper", 1), history("helper", 1));
        assert!(history("helper", 1) > history("helper", 0));

        let prompts = executed_prompts(lowered);
        assert_eq!(prompts["root/0"], vec![user("A")]);
        assert_eq!(
            prompts["root/1"],
            vec![user("A"), assistant("recorded A"), user("B")]
        );
        assert_eq!(
            prompts["fork/0"],
            vec![
                user("A"),
                assistant("recorded A"),
                user("B"),
                assistant("recorded B"),
                user("C")
            ]
        );
        assert_eq!(
            prompts["helper/1"],
            vec![user("H"), assistant("recorded H"), user("H2")]
        );
        for (node, prompt) in &prompts {
            assert!(
                !prompt.iter().any(|message| {
                    message
                        .get("content")
                        .and_then(Value::as_str)
                        .is_some_and(|content| content.starts_with("reply:"))
                }),
                "{node} must not carry a live reply: {prompt:?}"
            );
        }
    }

    /// `message_array_with_responses`: each request is its turn's authored
    /// array alone, with no live reply and no carried-over tools.
    #[test]
    fn message_array_with_responses_sends_each_turn_array_alone() {
        let user = |text: &str| json!({"role":"user","content":text});
        let assistant = |text: &str| json!({"role":"assistant","content":text});
        let tools = json!([{"type":"function","function":{"name":"read","parameters":{}}}]);
        let lowered = lowered_blocking(json!([
            {"session_id":"root","context_mode":"message_array_with_responses","turns":[
                {"messages":[user("A")],"tools":tools},
                {"messages":[user("A"),assistant("recorded A"),user("B")]},
                {"messages":[user("fresh")]}
            ]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        assert!(tools_handle(&graph, "root", 0).is_some());
        assert_eq!(tools_handle(&graph, "root", 1), None);
        // Each request counts its own array alone.
        assert!(input_tokens(&graph, "root", 1) > input_tokens(&graph, "root", 2));
        assert_eq!(
            input_tokens(&graph, "root", 2),
            graph
                .programs
                .node(metadata_node(&graph, "root", 2).1.program)
                .unwrap()
                .counts
                .tokens
        );
        let prompts = executed_prompts(lowered);
        assert_eq!(prompts["root/0"], vec![user("A")]);
        assert_eq!(
            prompts["root/1"],
            vec![user("A"), assistant("recorded A"), user("B")]
        );
        assert_eq!(prompts["root/2"], vec![user("fresh")]);
    }

    /// Textless multimodal turns have no authored text measurement. That
    /// absence survives later known and unknown delta turns and a FORK seed,
    /// rather than becoming a zero or a known-looking partial history.
    #[test]
    fn textless_multimodal_turns_keep_cumulative_and_fork_inputs_unknown() {
        let image = || {
            json!({"role":"user","content":[{
                "type":"input_image","image_url":"https://example.invalid/image.png"
            }]})
        };
        let user = |text: &str| json!({"role":"user","content":text});
        let lowered = lowered_blocking(json!([
            {"session_id":"root","context_mode":"deltas_with_responses","turns":[
                {"messages":[image()]},
                {"messages":[user("known follow-up")]},
                {"messages":[image()],"forks":[{"child":"fork"}]}
            ]},
            {"session_id":"fork","context_mode":"deltas_with_responses","turns":[
                {"messages":[user("child")]}
            ]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        for (conversation, turn) in [("root", 0), ("root", 1), ("root", 2), ("fork", 0)] {
            assert_eq!(
                optional_input_tokens(&graph, conversation, turn),
                None,
                "{conversation}/{turn} converted an unknown cumulative history into a measurement"
            );
        }
    }

    /// A snapshot's current complete count is authoritative. A textless first
    /// snapshot has no count, but a later snapshot with measurable text keeps
    /// its current count instead of losing it to prefix subtraction from an
    /// unknown predecessor.
    #[test]
    fn snapshot_input_uses_the_complete_current_count_after_an_unknown_prefix() {
        let image = || {
            json!({"role":"user","content":[{
                "type":"input_image","image_url":"https://example.invalid/image.png"
            }]})
        };
        let user = |text: &str| json!({"role":"user","content":text});
        let first = vec![image()];
        let second = vec![image(), user("known follow-up")];
        let lowered = lowered_blocking(json!([
            {"session_id":"root","context_mode":"message_array_without_responses","turns":[
                {"messages":first},
                {"messages":second.clone()}
            ]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        assert_eq!(optional_input_tokens(&graph, "root", 0), None);
        let current = crate::graph::dag_source::dag_jsonl_turn_token_counts(
            &serde_json::to_vec(&second).unwrap(),
            None,
            &TiktokenTokenizer::builtin(),
        )
        .unwrap()
        .0;
        assert!(current.is_some());
        assert_eq!(optional_input_tokens(&graph, "root", 1), current);
    }

    /// A recorded-response FORK child adds no splice of its own, but it still
    /// inherits its live parent's splices. Accounting follows that actual
    /// inventory, while Responses chaining follows the child's recorded mode.
    #[test]
    fn recorded_fork_inherits_live_reply_accounting_but_not_chaining() {
        let user = |text: &str| json!({"role":"user","content":text});
        let lowered = lowered_blocking(json!([
            {"session_id":"root","turns":[
                {"messages":[user("A")]},
                {"messages":[user("B")],"forks":[{"child":"fork"}]}
            ]},
            {"session_id":"fork","context_mode":"deltas_with_responses","turns":[
                {"messages":[user("C")]}
            ]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        let (_, root) = metadata_node(&graph, "root", 1);
        assert!(
            !root.metadata.contains_key(
                aiperf_core::model::graph::input::RESPONSE_CHAINING_DISABLED_METADATA
            )
        );
        let (_, child) = metadata_node(&graph, "fork", 0);
        assert_eq!(child.splice_channels(&graph).unwrap().count(), 2);
        assert_eq!(
            child.metadata
                [aiperf_core::model::graph::input::INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA],
            json!(true)
        );
        assert_eq!(
            child.metadata[aiperf_core::model::graph::input::RESPONSE_CHAINING_DISABLED_METADATA],
            json!(true)
        );
        assert_eq!(
            optional_input_tokens(&graph, "fork", 0),
            Some(graph.programs.node(child.program).unwrap().counts.tokens)
        );
    }

    /// `deltas_without_responses` keeps threading the live reply into the
    /// history after the turn it answered, carries `tools` forward to later
    /// turns and FORK children (oracle `BaseEndpoint._latest_turn_attr`), and
    /// stamps its static prompt — history plus tools — as the input length,
    /// flagged so the runtime adds the spliced live replies.
    #[test]
    fn deltas_without_responses_threads_the_live_reply() {
        let user = |text: &str| json!({"role":"user","content":text});
        let tools = json!([{"type":"function","function":{"name":"read","parameters":{}}}]);
        let lowered = lowered_blocking(json!([
            {"session_id":"root","turns":[
                {"messages":[user("A")],"tools":tools},
                {"messages":[user("B")],"forks":[{"child":"fork"}]}
            ]},
            {"session_id":"fork","turns":[{"messages":[user("C")]}]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        let root_tools = tools_handle(&graph, "root", 0);
        assert!(root_tools.is_some());
        assert_eq!(tools_handle(&graph, "root", 1), root_tools);
        assert_eq!(tools_handle(&graph, "fork", 0), root_tools);
        let history = |conversation: &str, turn: u64| {
            let node = metadata_node(&graph, conversation, turn).1;
            graph.programs.node(node.program).unwrap().counts.tokens
        };
        let tool_tokens = input_tokens(&graph, "root", 0) - history("root", 0);
        assert!(tool_tokens > 0, "tools are counted");
        for (conversation, turn) in [("root", 1), ("fork", 0)] {
            assert_eq!(
                input_tokens(&graph, conversation, turn),
                history(conversation, turn) + tool_tokens,
                "{conversation}/{turn}"
            );
            assert!(history(conversation, turn) > history("root", 0));
            assert_eq!(
                metadata_node(&graph, conversation, turn).1.metadata
                    [aiperf_core::model::graph::input::INPUT_TOKENS_EXCLUDE_LIVE_REPLIES_METADATA],
                json!(true)
            );
        }
        let (root0, _) = metadata_node(&graph, "root", 0);
        let live = json!({"role":"assistant","content":format!("reply:{root0}")});
        let prompts = executed_prompts(lowered);
        assert_eq!(prompts["root/1"], vec![user("A"), live.clone(), user("B")]);
        let (root1, _) = metadata_node(&graph, "root", 1);
        let live1 = json!({"role":"assistant","content":format!("reply:{root1}")});
        assert_eq!(
            prompts["fork/0"],
            vec![user("A"), live, user("B"), live1, user("C")]
        );
    }

    /// `message_array_without_responses` sends the bodies the linear engine
    /// (`ConversationSession`) sends for the same snapshots and live replies:
    /// each snapshot's extension of the previous one after the previous
    /// turn's live reply. Its static input length is the current snapshot's
    /// tokens, its tools are its own, and a snapshot that does not extend the
    /// previous one is refused with the linear engine's error.
    #[test]
    fn message_array_without_responses_matches_the_linear_engine() {
        let system = || json!({"role":"system","content":"sys"});
        let user = |text: &str| json!({"role":"user","content":text});
        let tools = json!([{"type":"function","function":{"name":"read","parameters":{}}}]);
        let snapshots = [
            vec![system(), user("A")],
            vec![system(), user("A"), user("B")],
            vec![system(), user("A"), user("B"), user("C1"), user("C2")],
        ];
        let lowered = lowered_blocking(json!([
            {"session_id":"root","context_mode":"message_array_without_responses","turns":[
                {"messages":snapshots[0],"tools":tools},
                {"messages":snapshots[1]},
                {"messages":snapshots[2]}
            ]}
        ]));
        let graph = lowered
            .parsed
            .resolve_trace_graph(&lowered.parsed.traces[0])
            .clone();
        assert!(tools_handle(&graph, "root", 0).is_some());
        assert_eq!(tools_handle(&graph, "root", 1), None);
        let snapshot_tokens = |turn: usize| {
            crate::graph::dag_source::dag_jsonl_turn_token_counts(
                &serde_json::to_vec(&snapshots[turn]).unwrap(),
                None,
                &TiktokenTokenizer::builtin(),
            )
            .unwrap()
            .0
            .unwrap()
        };
        assert!(
            input_tokens(&graph, "root", 0) > snapshot_tokens(0),
            "tools counted"
        );
        for turn in [1, 2] {
            assert_eq!(
                input_tokens(&graph, "root", turn as u64),
                snapshot_tokens(turn)
            );
            let node = metadata_node(&graph, "root", turn as u64).1;
            assert_eq!(
                node.metadata[aiperf_core::model::graph::input::LIVE_REPLIES_REQUIRED_METADATA],
                json!(true)
            );
        }
        let replies = (0..2)
            .map(|turn| {
                let (id, _) = metadata_node(&graph, "root", turn);
                json!({"role":"assistant","content":format!("reply:{id}")})
            })
            .collect::<Vec<_>>();
        let prompts = executed_prompts(lowered);
        assert_eq!(
            prompts["root/1"],
            vec![system(), user("A"), replies[0].clone(), user("B")],
            "the subsequent request keeps exactly one leading system and the live reply"
        );
        for turn in 0..3 {
            assert_eq!(
                prompts[&format!("root/{turn}")]
                    .iter()
                    .filter(|message| message["role"] == "system")
                    .count(),
                1,
                "turn {turn} must carry exactly one system message"
            );
        }

        // The linear engine's bodies for the same snapshots and replies.
        let mut store = LayeredSegmentBuilder::new();
        let mut conversation = crate::dataset::model::Conversation::new("root");
        for snapshot in &snapshots {
            conversation.turns.push(crate::dataset::model::Turn {
                raw_messages: Some(
                    store
                        .intern_raw(Bytes::from(serde_json::to_vec(snapshot).unwrap()))
                        .unwrap(),
                ),
                input_tokens: Some(1),
                ..crate::dataset::model::Turn::default()
            });
        }
        let dataset = crate::dataset::Dataset::new(
            vec![conversation],
            Arc::new(store.freeze().unwrap()),
            Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
            "sequential",
            ConversationContextMode::MessageArrayWithoutResponses,
        )
        .unwrap();
        let chat = aiperf_core::endpoints::EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &aiperf_core::registry::EndpointId::new("chat").unwrap(),
                aiperf_core::endpoints::RawEndpointConfig::default(),
            )
            .unwrap();
        let session = || {
            crate::dataset::request::ConversationSession::new(
                Arc::new(dataset.clone()),
                crate::dataset::model::SessionId::from("root"),
            )
            .unwrap()
        };
        let body = |session: &crate::dataset::request::ConversationSession| {
            session
                .materialize_prepared(
                    &crate::dataset::request::EndpointRequestMaterializer,
                    chat.as_ref(),
                    "model",
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    &aiperf_core::model::exchange::endpoint::Overrides::new(),
                    None,
                )
                .map(|request| {
                    let body: Value =
                        serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
                    body["messages"].as_array().unwrap().clone()
                })
        };
        let mut linear = session();
        for turn in 0..3 {
            linear.advance_to(turn).unwrap();
            assert_eq!(
                prompts[&format!("root/{turn}")],
                body(&linear).unwrap(),
                "turn {turn}"
            );
            if turn < 2 {
                linear
                    .capture_response_in(
                        aiperf_core::endpoints::models::Turn {
                            raw_messages: Some(vec![replies[turn].clone()]),
                            ..aiperf_core::endpoints::models::Turn::default()
                        },
                        1,
                        Some(0),
                        crate::dataset::request::ReplyProvenance::Neutral,
                    )
                    .unwrap();
            }
        }
        // A turn whose predecessor's reply was never captured is refused; the
        // graph runtime refuses the same node with the same text
        // (`LIVE_REPLIES_REQUIRED_METADATA`).
        let mut unanswered = session();
        unanswered.advance_to(0).unwrap();
        body(&unanswered).unwrap();
        unanswered.advance_to(1).unwrap();
        let refusal = body(&unanswered).unwrap_err().to_string();
        assert!(
            refusal.ends_with(
                "conversation \"root\" is missing the live response after snapshot turn 0"
            ),
            "{refusal}"
        );

        let error = current_thread_runtime()
            .block_on(compile_dag_jsonl_input(
                GraphInputConfig {
                    load: LoadConfig::new(DatasetSource::Inline(json!([
                        {"session_id":"root","context_mode":"message_array_without_responses",
                         "turns":[{"messages":[user("A")]},{"messages":[user("B")]}]}
                    ]))),
                    root_limit: None,
                },
                &TiktokenTokenizer::builtin(),
            ))
            .err()
            .expect("a snapshot that does not extend its predecessor is refused");
        assert!(
            error.0.contains(
                "conversation \"root\" turn 1 is not a prefix-extending message-array snapshot"
            ),
            "{}",
            error.0
        );
    }

    /// Build the authored catalog directly, so a test can measure or lower it
    /// without going through `compile_dag_jsonl_input`'s one-shot path.
    async fn catalog(value: Value) -> GraphCatalog {
        let program = crate::graph::dag_source::load_dag_jsonl_program(&LoadConfig::new(
            DatasetSource::Inline(value),
        ))
        .await
        .unwrap();
        crate::graph::input::catalog_from_program(program, None, &TiktokenTokenizer::builtin())
            .unwrap()
    }

    fn current_thread_runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
    }

    /// One root conversation forking to `children` distinct leaf conversations.
    fn star(children: usize) -> Value {
        let forks = (0..children)
            .map(|index| json!({"child": format!("leaf-{index}")}))
            .collect::<Vec<_>>();
        let mut rows = vec![json!({
            "session_id": "root",
            "turns": [{"messages": [{"role": "user", "content": "root"}], "forks": forks}],
        })];
        for index in 0..children {
            rows.push(json!({
                "session_id": format!("leaf-{index}"),
                "turns": [{"messages": [{"role": "user", "content": format!("leaf {index}")}]}],
            }));
        }
        json!(rows)
    }

    /// One linear FORK chain of `depth` conversations.
    fn chain(depth: usize) -> Value {
        let rows = (0..depth)
            .map(|index| {
                let mut turn = json!({
                    "messages": [{"role": "user", "content": format!("level {index}")}],
                });
                if index + 1 < depth {
                    turn["forks"] = json!([{"child": format!("chain-{}", index + 1)}]);
                }
                json!({"session_id": format!("chain-{index}"), "turns": [turn]})
            })
            .collect::<Vec<_>>();
        json!(rows)
    }

    /// A wide graph must be measured in O(V + E), not O(sum of children^2).
    ///
    /// A valid wide star has chain depth 2, but a traversal that re-collects
    /// the root's children on every visit examines `children * (children + 1)`
    /// entries before any lowering runs — for `star(10_000)`, which is a root
    /// plus 10,000 children, that is 10,000 * 10,001 = 100,010,000. The
    /// counted-work assertion below fails on that quadratic version and passes
    /// once each conversation's children are collected once.
    #[test]
    fn wide_graph_chain_depth_is_linear_in_child_visits() {
        const CHILDREN: usize = 10_000;
        let catalog = current_thread_runtime().block_on(catalog(star(CHILDREN)));
        assert_eq!(catalog.roots.len(), 1);

        CHILD_VISITS.with(|visits| visits.set(0));
        let depth = catalog_chain_depth(&catalog);
        let visits = CHILD_VISITS.with(std::cell::Cell::get);

        // Width does not add depth: the root plus one leaf level is two.
        assert_eq!(depth, 2);
        // Linear measurement collects the root's CHILDREN entries once and each
        // leaf's zero entries once. The quadratic version re-collected the
        // root's children on every one of its CHILDREN + 1 visits.
        let linear_bound = 2 * (CHILDREN + 1);
        assert!(
            visits <= linear_bound,
            "child visits {visits} must stay linear (<= {linear_bound}) for a {CHILDREN}-wide star"
        );
    }

    /// The per-expansion cycle witness must examine a linear number of ancestors.
    ///
    /// A linear FORK chain nests one `expand_conversation` per level, and each
    /// expansion asked "is this conversation already on the active path" by
    /// scanning the whole path. For a `DEPTH`-deep chain the path holds `k`
    /// conversations before the `k`-th expansion, so that is
    /// `DEPTH * (DEPTH - 1) / 2` candidate examinations; answering the same
    /// question from a set costs one per expansion.
    ///
    /// The tally is owned by the active-path module, not by this call site, and
    /// it counts element-wise comparisons rather than accessor calls. That is
    /// what lets it observe a restored scan: the direct form
    /// `self.active_path.ordered.iter().any(..)` does not compile outside the
    /// owner module, and the same scan written inside it is counted by
    /// `ActivePathId`'s `PartialEq`. The bound below fails on the scanning
    /// version and passes on the set version.
    #[test]
    fn cycle_witness_examines_a_linear_number_of_ancestor_candidates() {
        const DEPTH: usize = 60;
        const {
            assert!(
                DEPTH < INLINE_LOWERING_DEPTH,
                "the tally is thread-local, so the lowering must stay on the caller's thread"
            )
        };
        let catalog = current_thread_runtime().block_on(catalog(chain(DEPTH)));

        ACTIVE_PATH_PROBES.with(|probes| probes.set(0));
        lower_catalog(&catalog).expect("a linear fork chain must lower");
        let probes = ACTIVE_PATH_PROBES.with(std::cell::Cell::get);

        // Not vacuous: every expansion examines at least one candidate. A zero
        // tally would mean the witness never ran on this thread, which would
        // make the linear bound below pass for the wrong reason.
        assert!(
            probes >= DEPTH,
            "only {probes} ancestor candidates examined for {DEPTH} expansions"
        );
        assert!(
            probes <= 2 * DEPTH,
            "ancestor candidates examined {probes} must stay linear (<= {}) for a \
             {DEPTH}-deep chain",
            2 * DEPTH
        );
    }

    /// The sized-thread path must lower exactly what the inline path lowers.
    ///
    /// A chain just past `INLINE_LOWERING_DEPTH` takes the scoped-thread path in
    /// `lower_catalog`; the same catalog is lowered inline here (on a stack
    /// sized the same way) and the two serialized graphs must be identical.
    #[test]
    fn scoped_lowering_matches_inline_lowering_byte_for_byte() {
        let depth = INLINE_LOWERING_DEPTH + 16;
        let catalog = current_thread_runtime().block_on(catalog(chain(depth)));
        assert_eq!(catalog_chain_depth(&catalog), depth);

        let stack_size = LOWERING_STACK_BASE + depth * LOWERING_STACK_PER_LEVEL;
        let inline_catalog = catalog.clone();
        let inline = std::thread::Builder::new()
            .stack_size(stack_size)
            .spawn(move || lower_catalog_inner(&inline_catalog))
            .unwrap()
            .join()
            .unwrap()
            .expect("inline lowering must succeed");
        let scoped = lower_catalog(&catalog).expect("scoped lowering must succeed");

        let inline_bytes = serde_json::to_vec(&inline.parsed).unwrap();
        let scoped_bytes = serde_json::to_vec(&scoped.parsed).unwrap();
        assert_eq!(
            inline_bytes, scoped_bytes,
            "the sized-thread path must serialize byte-identically to the inline path"
        );
        assert!(
            Arc::ptr_eq(&inline.segments, &scoped.segments),
            "both paths must carry the same authored segment store"
        );
    }
}
