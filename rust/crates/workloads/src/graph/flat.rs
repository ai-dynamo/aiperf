// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Flat-graph fast path: a straight-line executor for an eligible single-LLM-node
//! trace that reuses the graph dispatch/measure seam without the general
//! scheduler, channel store, or trace context.
//!
//! A behavior graph needs channel versioning, fan-in readiness, and successor
//! scheduling. A degenerate single-request trace needs none of that: it admits,
//! dispatches one node, and finishes. [`FlatGraphActor`] executes exactly that
//! line over the same [`GraphSink`], [`PromptMaterializer`], and
//! [`NodeDispatchPolicy`] the general executor uses, so the emitted
//! `RequestRecord` is identical by construction while the per-trace fixed
//! overhead collapses to one materialize + one dispatch.

use std::cell::{Cell, RefCell};
#[cfg(test)]
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::{Arc, OnceLock};

use tokio::sync::Notify;

use crate::graph::errors::TraceError;
use crate::graph::execution::TraceCompletion;
use crate::graph::materialize::PromptMaterializer;
use crate::graph::policy::{
    GraphPolicyError, NodeDispatchInfo, NodeDispatchPolicy, NodeFailure, NodeFailureDisposition,
    NodeFailureKind, NodeFailurePolicy,
};
use crate::graph::sink::{
    GraphDispatchContext, GraphReplyStatus, GraphSink, TraceInstanceId, TraceSubphase,
};
use aiperf_core::model::exchange::wire::WireMessage;
use aiperf_core::model::graph::model::{
    ExecutableGraphNode, GraphRecord, GraphTracePlan, START_NODE_ID,
};
use aiperf_core::model::metrics::Phase;

/// Returns `true` when `graph` is an eligible flat trace: exactly one `LlmNode`,
/// that node declares no channel-requirement inputs (no fan-in), its prompt
/// program contains no `PromptItem::Splice`, it carries no known current-turn
/// scope, its request spec has no recorded raw-message provenance, it has no
/// positive minimum-start delay, and no `START` edge carries a positive
/// minimum-start, start-anchored, or first-token delay (the flat line runs no firing gate).
/// Every other shape — zero nodes, more than one node, a node awaiting a
/// produced channel, or a node whose
/// prompt splices a channel (even one seeded only by `initial_state`, which
/// needs no fan-in wait but still needs a real runtime value the flat path's
/// empty inputs map cannot supply) — is ineligible and falls to the general
/// `TraceExecutor`. A tool node is deliberately ineligible: static tool replay
/// has no execution semantics yet and must reach the typed refusal in the full
/// executor instead of being mistaken for an inference request.
///
/// Known current-turn scope, including an explicitly empty scope, requires the
/// general executor's source-owned request materialization. The flat actor's
/// message-only construction must not replace that provenance with unknown.
///
/// Raw-message provenance is excluded because the routes treat it
/// differently: the general executor runs raw-provenance nodes through the
/// admission variant, which carries the compiled wires verbatim but applies
/// the cache-bust marked program when a marker exists, while the flat
/// dispatch contract (`GraphSink::dispatch_request_with_context`, which
/// receives the typed materialized request) always emits the plain compiled
/// wires. A raw-provenance node admitted to the flat path would therefore
/// emit different request bytes than the general executor whenever a
/// cache-bust marker applies. Lowered-wire request fields (tools,
/// model, extra body) carry no such
/// rendering difference: they travel the typed `MaterializedGraphRequest` path
/// (`materialize.rs`) independently of how the prompt itself renders, so they
/// stay eligible.
pub fn is_flat_graph(graph: &GraphRecord) -> bool {
    if graph.edges.iter().any(|edge| {
        edge.source == START_NODE_ID
            && (edge.min_start_delay_us.is_some_and(|delay| delay > 0.0)
                || edge.delay_after_predecessor_start_us.is_some()
                || edge.delay_after_predecessor_first_token_us.is_some())
    }) {
        return false;
    }
    let mut nodes = graph.nodes.values();
    match (nodes.next(), nodes.next()) {
        (Some(ExecutableGraphNode::Llm(only)), None) => {
            only.inputs.is_empty()
                && !only.min_start_delay_us.is_some_and(|delay| delay > 0.0)
                && only.current_turn_messages.is_none()
                && only
                    .splice_channels(graph)
                    .is_ok_and(|mut channels| channels.next().is_none())
                && !only
                    .request
                    .as_ref()
                    .is_some_and(|request| request.uses_recorded_raw_messages())
        }
        _ => false,
    }
}

/// Name of the environment variable backing [`flatgraph_disabled`].
///
/// @env type: bool
/// @env default: const
/// @env description: Kill-switch for the flat-graph fast path: forces the general trace executor everywhere, e.g. to drive the flat and full arms of the same benchmark for byte-parity validation. Truthy spellings are exactly `1` or case-insensitive `true` with no trimming (`yes`/`on`/whitespace-padded values do NOT count); any other value, including a non-Unicode value, leaves the flat path enabled. Read once per process and cached.
const DISABLE_FLATGRAPH_ENV: &str = "AIPERF_DISABLE_FLATGRAPH";
const DEFAULT_DISABLE_FLATGRAPH: bool = false;

/// Global kill-switch for the flat fast path, read once from the
/// `AIPERF_DISABLE_FLATGRAPH` environment variable (`1`/`true` forces the general
/// executor everywhere). This lets an external `aiperf profile` run drive the flat
/// and full arms of the same benchmark for byte-parity validation without changing
/// the workload. Read once and cached; negligible cost on the hot path.
pub fn flatgraph_disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(flatgraph_disabled_from_environment)
}

/// Reads and interprets `AIPERF_DISABLE_FLATGRAPH` without caching, so unit tests
/// can exercise the accepted spellings; [`flatgraph_disabled`] caches this behind
/// a `OnceLock` on the hot path. A read error (non-Unicode value) maps to `false`.
fn flatgraph_disabled_from_environment() -> bool {
    aiperf_core::env::read_raw(DISABLE_FLATGRAPH_ENV)
        .map(|value| value.is_some_and(|value| value == "1" || value.eq_ignore_ascii_case("true")))
        .unwrap_or(DEFAULT_DISABLE_FLATGRAPH)
}

/// A `TraceContext`-free cancellation latch for the flat path. A placement backend
/// holds a `Weak` to it and trips it from `cancel_inflight`; the actor selects on
/// [`FlatAbort::tripped`] around admission and dispatch. Single-threaded and
/// worker-local — no cross-thread synchronization.
pub struct FlatAbort {
    flag: Cell<bool>,
    notify: Notify,
    published_prompt: RefCell<Option<crate::graph::materialize::GraphPrompt>>,
}

struct FlatPromptLease<'a>(&'a FlatAbort);

impl Drop for FlatPromptLease<'_> {
    fn drop(&mut self) {
        self.0.published_prompt.borrow_mut().take();
    }
}

impl aiperf_core::host_probe::memory_footprint::MemoryFootprintSource for FlatAbort {
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        tracker.unknown("graph.flat.abort_notify_waiters");
        if let Some(prompt) = self.published_prompt.borrow().as_ref() {
            prompt.record_worker_scope_memory(tracker);
        }
    }
}

impl FlatAbort {
    /// Create an untripped latch.
    pub fn new() -> Rc<Self> {
        Rc::new(Self {
            flag: Cell::new(false),
            notify: Notify::new(),
            published_prompt: RefCell::new(None),
        })
    }

    /// Mark the trace cancelled and wake any waiter.
    pub fn trip(&self) {
        self.flag.set(true);
        self.notify.notify_waiters();
    }

    /// `true` once tripped.
    pub fn is_tripped(&self) -> bool {
        self.flag.get()
    }

    /// Resolve once the latch is tripped (immediately if already tripped). Safe
    /// under a current-thread runtime: the flag check and waiter registration
    /// happen with no intervening await, so a concurrent `trip` cannot be lost.
    pub async fn tripped(&self) {
        loop {
            if self.flag.get() {
                return;
            }
            self.notify.notified().await;
        }
    }
}

/// The node-kind tag admission diagnostics report. The flat gate names the
/// node's real kind rather than a hardcoded `"tool"`.
fn node_kind_label(node: &ExecutableGraphNode) -> &'static str {
    match node {
        ExecutableGraphNode::Llm(_) => "llm",
        ExecutableGraphNode::NoRequest(_) => "no_request",
        ExecutableGraphNode::Tool(_) => "tool",
    }
}

/// Straight-line executor for an eligible single-LLM-node trace. Reuses the graph
/// `sink`/materializer/policy; allocates no scheduler, channel store, or context.
pub struct FlatGraphActor<M: WireMessage> {
    sink: Rc<dyn GraphSink<M>>,
    materializer: Rc<dyn PromptMaterializer>,
    node_policy: Rc<dyn NodeDispatchPolicy>,
    node_failure: Rc<dyn NodeFailurePolicy>,
}

impl<M: WireMessage + 'static> FlatGraphActor<M> {
    /// Build a flat actor over the same graph seams the general executor uses.
    pub fn new(
        sink: Rc<dyn GraphSink<M>>,
        materializer: Rc<dyn PromptMaterializer>,
        node_policy: Rc<dyn NodeDispatchPolicy>,
        node_failure: Rc<dyn NodeFailurePolicy>,
    ) -> Self {
        Self {
            sink,
            materializer,
            node_policy,
            node_failure,
        }
    }

    /// Execute the eligible trace as one admitted, measured dispatch. Emits no
    /// channel write (a terminal 1-node trace has no downstream reader) and
    /// schedules no successor. Returns `Ok` on completion, cancellation, or a
    /// failed dispatch whose failure policy continues. `phase` is the trace
    /// execution's own phase, carried into the dispatch context exactly as the
    /// sink's message-only delegate would derive it.
    pub async fn run(
        &self,
        plan: GraphTracePlan,
        phase: Phase,
        abort: &FlatAbort,
    ) -> Result<TraceCompletion, TraceError> {
        let trace_id: Arc<str> = Arc::from(plan.trace.id.as_str());
        let (node_id, node) = plan.graph.nodes.iter().next().ok_or_else(|| {
            TraceError::Other(format!("flat trace {trace_id:?} has no executable node"))
        })?;
        let Some(node) = node.as_llm() else {
            // The flat path dispatches exactly one inference node: a
            // request-free gate or a tool node is refused here, named by its
            // real kind rather than a hardcoded "tool".
            return Err(TraceError::UnsupportedNode {
                node_id: node_id.clone(),
                kind: node_kind_label(node),
            });
        };

        self.materializer.prepare_graph(&plan.graph);
        // Eligible programs contain only static views, so no channel inputs are needed.
        let empty = crate::graph::channel_store::ChannelSnapshot::new();
        let messages = self
            .materializer
            .publish_snapshot(&plan.graph, node, empty)
            .map_err(|error| TraceError::Other(error.to_string()))?;
        // Typed lifecycle provenance for this trace's dispatch. The gate only
        // admits the profiling subphase, and the context phase is the trace
        // execution's own phase (the value the sink's message-only delegate
        // derived internally), so publication behavior is unchanged.
        let context = GraphDispatchContext {
            phase,
            trace_subphase: TraceSubphase::Profiling,
            trace_instance: TraceInstanceId::new(trace_id.as_ref()),
        };
        // Publish once and keep the full typed request: dispatch must retain
        // the node's actual streaming flag and materialized fields, not a
        // message-only reconstruction.
        self.sink
            .record_scheduled_node(node_id, phase, TraceSubphase::Profiling);
        // Materialize through the owner rather than rebuilding the struct here.
        // An inline literal would hardcode `token_ids: None` (and
        // `tools`/`model`/`additional_body`), so a flat trace of a token-native
        // node would silently re-encode the placeholder message instead of
        // dispatching the node's authored token ids — and it would bypass the
        // trait's own fail-closed guard, which refuses a token handle that a
        // lightweight materializer cannot resolve. This call delivers the
        // node's actual materialized fields, not a message-only reconstruction.
        let materialized = self
            .materializer
            .materialize_request(node, messages)
            .map_err(|error| TraceError::Other(error.to_string()))?;
        let request = self
            .sink
            .publish_request(node_id, materialized, Some(&context));
        // Keep newly published backing visible while admission or dispatch waits.
        *abort.published_prompt.borrow_mut() = Some(request.prompt.clone());
        let _publication = FlatPromptLease(abort);

        let info = NodeDispatchInfo {
            trace_id: trace_id.clone(),
            node_id: node_id.clone(),
            max_tokens: node.max_tokens,
            // A flat trace is one node with no fan-in: always the root turn.
            is_dag_child: false,
        };
        let admit = self.node_policy.admit(&info);
        tokio::pin!(admit);
        let permit = tokio::select! {
            biased;
            () = abort.tripped() => return Ok(TraceCompletion::Exhausted),
            result = &mut admit => match result {
                Ok(permit) => permit,
                Err(GraphPolicyError::StoppedByCondition) => return Ok(TraceCompletion::Exhausted),
                Err(error) => return Err(TraceError::Other(error.to_string())),
            },
        };

        let options = permit.options();
        let first_token_seen = Cell::new(false);
        let on_first_token = || {
            if !first_token_seen.replace(true) {
                permit.on_first_token();
            }
        };
        let dispatch = self.sink.dispatch_request_with_context(
            node_id,
            request,
            &context,
            options,
            &on_first_token,
        );
        tokio::pin!(dispatch);
        let reply = tokio::select! {
            biased;
            result = &mut dispatch => result,
            () = abort.tripped() => return Ok(TraceCompletion::Exhausted),
        };
        if abort.is_tripped() {
            return Ok(TraceCompletion::Exhausted);
        }

        // Classify the terminal exactly as the general executor does: a Completed
        // reply is Ok; a Failed/Cancelled reply or a sink error becomes a
        // `NodeFailure` whose disposition (from the same `node_failure` policy)
        // decides Continue (Ok) vs Abort (Err). The sink already emitted the
        // RequestRecord in every case.
        let (kind, message, provider_failure) = match reply {
            Ok(reply) => {
                permit.on_terminal(match reply.status {
                    GraphReplyStatus::PhaseCancelled => GraphReplyStatus::Cancelled,
                    GraphReplyStatus::TraceCompleted => GraphReplyStatus::Completed,
                    status => status,
                });
                match reply.status {
                    GraphReplyStatus::Completed => return Ok(TraceCompletion::Exhausted),
                    GraphReplyStatus::TraceCompleted => {
                        return Ok(TraceCompletion::CompletedByNode {
                            evidence: reply.completion_evidence,
                        });
                    }
                    GraphReplyStatus::PhaseCancelled => return Ok(TraceCompletion::Exhausted),
                    GraphReplyStatus::Failed => (
                        NodeFailureKind::FailedReply,
                        "backend returned a failed reply".to_string(),
                        false,
                    ),
                    GraphReplyStatus::Cancelled => (
                        NodeFailureKind::CancelledReply,
                        "backend returned a cancelled reply".to_string(),
                        false,
                    ),
                }
            }
            Err(error) => {
                permit.on_terminal(GraphReplyStatus::Failed);
                let provider_failure = matches!(
                    error.downcast_ref::<TraceError>(),
                    Some(TraceError::ProviderFailure)
                );
                (NodeFailureKind::Sink, error.to_string(), provider_failure)
            }
        };

        let failure = NodeFailure {
            trace_id,
            node_id: node_id.clone(),
            kind,
            message,
        };
        match self.node_failure.on_failure(&failure) {
            NodeFailureDisposition::ContinueWithEmpty => Ok(TraceCompletion::Exhausted),
            NodeFailureDisposition::AbortTrace => {
                let message = format!(
                    "graph node {:?} failed ({:?}): {}",
                    failure.node_id, failure.kind, failure.message
                );
                if provider_failure {
                    Err(TraceError::ProviderFailure)
                } else if failure.kind == NodeFailureKind::CancelledReply {
                    Err(TraceError::Cancelled(message))
                } else {
                    Err(TraceError::Other(message))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::sink::GraphReply;
    use aiperf_core::model::exchange::wire::OpenAiChatMessage;
    use aiperf_core::model::graph::model::{ChannelRequirement, Count, LlmNode, TraceRecord};
    use anyhow::Result;
    use async_trait::async_trait;
    use bytes::Bytes;
    use std::cell::RefCell;

    /// Serializes the `AIPERF_DISABLE_FLATGRAPH`-mutating tests; the read itself
    /// is exercised through the uncached `flatgraph_disabled_from_environment`
    /// so test values never reach an assertion through the production cache.
    static ENV_GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn clear_disable_flatgraph() {
        unsafe { std::env::remove_var(DISABLE_FLATGRAPH_ENV) };
    }

    /// Initialize the production `OnceLock` from the clean harness environment
    /// before a test opens a set window. `ENV_GUARD` only serializes these
    /// tests against each other; without this pin, a concurrent execution test
    /// in the same process could make the cached first read while a set window
    /// is open and latch the flat path off process-wide.
    ///
    /// Clear comes first on purpose: a test that panicked inside its set
    /// window leaves the variable set, and recovery (remove it, then pin)
    /// beats a diagnostic that would fail every later test and hide the
    /// original panic. A harness-exported variable is indistinguishable from
    /// that leftover once cleared, so no separate export check is attempted.
    fn pin_production_cache_from_clean_environment() {
        clear_disable_flatgraph();
        assert!(
            !flatgraph_disabled(),
            "the flat-path cache already latched a set window: an env-mutating test ran before its pin"
        );
    }

    #[test]
    fn env_var_1_disables_the_flat_path() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pin_production_cache_from_clean_environment();
        unsafe { std::env::set_var(DISABLE_FLATGRAPH_ENV, "1") };
        assert!(flatgraph_disabled_from_environment());
        clear_disable_flatgraph();
    }

    #[test]
    fn env_var_true_spellings_disable_the_flat_path() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pin_production_cache_from_clean_environment();
        for value in ["true", "TRUE", "TrUe"] {
            clear_disable_flatgraph();
            unsafe { std::env::set_var(DISABLE_FLATGRAPH_ENV, value) };
            assert!(
                flatgraph_disabled_from_environment(),
                "{value:?} must disable the flat path"
            );
        }
        clear_disable_flatgraph();
    }

    #[test]
    fn unrecognized_env_values_do_not_disable_the_flat_path() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        // The truthy set is exactly `1` and case-insensitive `true`, with no
        // trimming: every other spelling leaves the flat path enabled.
        pin_production_cache_from_clean_environment();
        for value in ["0", "false", "yes", "on", " true", "true ", ""] {
            clear_disable_flatgraph();
            unsafe { std::env::set_var(DISABLE_FLATGRAPH_ENV, value) };
            assert!(
                !flatgraph_disabled_from_environment(),
                "{value:?} must not disable the flat path"
            );
        }
        clear_disable_flatgraph();
    }

    #[test]
    fn missing_env_var_leaves_the_flat_path_enabled() {
        let _guard = ENV_GUARD
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        pin_production_cache_from_clean_environment();
        assert!(!flatgraph_disabled_from_environment());
    }

    fn llm_node(inputs: Vec<ChannelRequirement>) -> LlmNode {
        LlmNode {
            output: "out".into(),
            streaming: true,
            inputs,
            min_start_delay_us: None,
            max_tokens: Some(4),
            program: Default::default(),
            request: None,
            recorded_assistant_response: None,
            current_turn_messages: None,
            metadata: BTreeMap::new(),
        }
    }

    fn graph(nodes: Vec<(&str, LlmNode)>) -> GraphRecord {
        GraphRecord {
            nodes: Arc::new(
                nodes
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), ExecutableGraphNode::Llm(v)))
                    .collect(),
            ),
            ..GraphRecord::default()
        }
    }

    fn no_request_plan(trace_id: &str) -> GraphTracePlan {
        use aiperf_core::model::graph::model::{NoRequestNode, NoRequestSpec};
        GraphTracePlan {
            graph: GraphRecord {
                nodes: Arc::new(
                    [(
                        "n0".to_string(),
                        ExecutableGraphNode::NoRequest(NoRequestNode {
                            output: "gate_out".into(),
                            inputs: Vec::new(),
                            control: NoRequestSpec {
                                think_time: None,
                                round_index: None,
                                is_graph_entry: true,
                                is_graph_terminal: false,
                            },
                            metadata: BTreeMap::new(),
                        }),
                    )]
                    .into_iter()
                    .collect(),
                ),
                ..GraphRecord::default()
            },
            trace: TraceRecord {
                id: trace_id.into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        }
    }

    /// The flat gate refuses a request-free gate node (no inference dispatch
    /// exists) and names its real kind rather than a tool label.
    #[tokio::test(flavor = "current_thread")]
    async fn flat_actor_refuses_a_request_free_gate_with_its_real_kind() {
        let sink = Rc::new(RecordingSink::default());
        let actor: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
            sink.clone(),
            Rc::new(StubMaterializer),
            Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
            Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
        );
        let abort = FlatAbort::new();
        let error = actor
            .run(no_request_plan("t-gate"), Phase::Profiling, &abort)
            .await
            .expect_err("a request-free gate has no inference node to dispatch");
        assert!(
            matches!(
                error,
                TraceError::UnsupportedNode { ref node_id, kind: "no_request" } if node_id == "n0"
            ),
            "the refusal names the gate and its real kind: {error:?}"
        );
        assert!(sink.calls.borrow().is_empty(), "no dispatch was attempted");
    }

    fn one_node_plan(trace_id: &str) -> GraphTracePlan {
        GraphTracePlan {
            graph: graph(vec![("n0", llm_node(vec![]))]),
            trace: TraceRecord {
                id: trace_id.into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        }
    }

    #[test]
    fn single_node_no_inputs_is_flat() {
        assert!(is_flat_graph(&graph(vec![("a", llm_node(vec![]))])));
    }

    #[test]
    fn known_current_turn_scope_excludes_otherwise_flat_compiled_graphs() {
        use aiperf_core::model::graph::model::LlmRequestSpec;
        use aiperf_core::segment_store::LayeredSegmentBuilder;
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
        use aiperf_core::segment_store::segment::SegmentStore;

        let mut store = LayeredSegmentBuilder::new();
        let source = store
            .intern_raw(Bytes::from_static(
                br#"[{ "role" : "user", "content" : "held current" }]"#,
            ))
            .unwrap();
        let handles =
            aiperf_core::model::graph::segment::compile_message_array(&mut store, source).unwrap();
        let mut programs = ProgramBuilder::new();
        let program = programs
            .node(
                None,
                &[PromptItem::Seg(store.view(handles[0]).unwrap())],
                0,
                0,
                &store,
            )
            .unwrap();
        let programs = programs.finish();
        let store = store.freeze().unwrap();
        for request in [None, Some(LlmRequestSpec::new(None, None, None))] {
            for current in [None, Some(Vec::new()), Some(handles.clone())] {
                let mut node = llm_node(vec![]);
                node.program = program;
                node.request = request.clone();
                node.current_turn_messages = current.clone();
                aiperf_core::model::graph::validate::validate_current_turn_messages(
                    &node, &programs, &store,
                )
                .unwrap();
                let mut graph = graph(vec![("a", node)]);
                graph.programs = programs.clone();
                assert_eq!(is_flat_graph(&graph), current.is_none());
            }
        }
    }

    #[test]
    fn non_completion_start_anchor_is_not_flat() {
        let graph: GraphRecord = serde_json::from_str(
            r#"{"nodes":{"a":{"kind":"llm","output":"out"}},"edges":[{"edge_type":"static","source":"START","target":"a","delay_after_predecessor_start_us":1.0}]}"#,
        )
        .expect("valid graph");
        assert!(!is_flat_graph(&graph));
    }

    #[test]
    fn node_min_start_delay_is_not_flat() {
        let mut node = llm_node(vec![]);
        node.min_start_delay_us = Some(250_000.0);
        assert!(!is_flat_graph(&graph(vec![("a", node)])));
    }

    #[test]
    fn start_edge_min_start_delay_is_not_flat() {
        let graph: GraphRecord = serde_json::from_str(
            r#"{"nodes":{"a":{"kind":"llm","output":"out"}},"edges":[{"edge_type":"static","source":"START","target":"a","min_start_delay_us":250000.0}]}"#,
        )
        .expect("valid graph");
        assert!(!is_flat_graph(&graph));
    }

    #[test]
    fn zero_node_min_start_delay_stays_flat() {
        let mut node = llm_node(vec![]);
        node.min_start_delay_us = Some(0.0);
        assert!(is_flat_graph(&graph(vec![("a", node)])));
    }

    #[test]
    fn zero_start_edge_min_start_delay_stays_flat() {
        let graph: GraphRecord = serde_json::from_str(
            r#"{"nodes":{"a":{"kind":"llm","output":"out"}},"edges":[{"edge_type":"static","source":"START","target":"a","min_start_delay_us":0.0}]}"#,
        )
        .expect("valid graph");
        assert!(is_flat_graph(&graph));
    }

    #[test]
    fn single_node_with_splice_item_is_not_flat() {
        // A channel reference seeded only by `initial_state` (e.g. `@messages`)
        // needs no fan-in wait (inputs stays empty) but still lowers to a
        // `PromptItem::Splice` that needs a real runtime value. The flat path's
        // empty inputs map would silently drop it, so this must fall to the
        // general executor; otherwise a single-node authored `conditional_graph`
        // trace referencing `initial_state` content would dispatch an empty or
        // malformed prompt (a FailedReply).
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem, SpliceKey};
        let store = aiperf_core::segment_store::LayeredSegmentStore::default();
        let mut programs = ProgramBuilder::default();
        let mut node = llm_node(vec![]);
        node.program = programs
            .node(None, &[PromptItem::Splice(SpliceKey(0))], 0, 0, &store)
            .unwrap();
        let mut graph = graph(vec![("a", node)]);
        graph.programs = programs.finish();
        graph.program_channels = std::sync::Arc::new(vec!["messages".into()]);
        assert!(!is_flat_graph(&graph));
    }

    #[test]
    fn zero_nodes_is_not_flat() {
        assert!(!is_flat_graph(&graph(vec![])));
    }

    #[test]
    fn two_nodes_is_not_flat() {
        assert!(!is_flat_graph(&graph(vec![
            ("a", llm_node(vec![])),
            ("b", llm_node(vec![])),
        ])));
    }

    #[test]
    fn single_node_with_channel_input_is_not_flat() {
        let req = ChannelRequirement {
            channel: "dep".into(),
            count: Count::default(),
        };
        assert!(!is_flat_graph(&graph(vec![("a", llm_node(vec![req]))])));
    }

    #[test]
    fn single_node_with_recorded_raw_messages_is_not_flat() {
        // Raw-message provenance forces the general executor's
        // variant/structural route, which applies the cache-bust marked
        // program when a marker exists; the flat route always emits the plain
        // compiled wires, so the routes can diverge.
        use aiperf_core::model::graph::model::LlmRequestSpec;
        let mut node = llm_node(vec![]);
        node.request = Some(LlmRequestSpec::raw_messages(None, None, None));
        assert!(!is_flat_graph(&graph(vec![("a", node)])));
    }

    #[test]
    fn single_node_with_lowered_request_fields_stays_flat() {
        // Tools/model/extra-body handles travel the typed
        // `MaterializedGraphRequest` path independently of prompt rendering,
        // so a lowered-wire request spec must not de-flat the node.
        use aiperf_core::model::graph::model::LlmRequestSpec;
        let mut node = llm_node(vec![]);
        node.request = Some(LlmRequestSpec::new(
            Some(aiperf_core::model::exchange::endpoint::Handle::from_raw(0)),
            Some("authored/model".to_string()),
            Some(aiperf_core::model::exchange::endpoint::Handle::from_raw(1)),
        ));
        assert!(is_flat_graph(&graph(vec![("a", node)])));
    }

    #[test]
    fn raw_provenance_plain_routes_agree_and_marked_routes_diverge() {
        // Witness for the raw-provenance eligibility guard under
        // the exact-wire contract: with no marker the general route's
        // admitted variant carries the compiled wires verbatim, so both
        // routes emit the ORIGINAL bytes; with a cache-bust marker only the
        // general route splices it into the effective content token — the
        // remaining divergence the guard exists for.
        use aiperf_core::model::graph::model::LlmRequestSpec;
        use aiperf_core::segment_store::SegmentStore;
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
        let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
        let original = br#"{ "role" : "user", "content" : "x" }"#;
        let handle = store.intern_raw(Bytes::from_static(original)).unwrap();
        let view = store.view(handle).unwrap();
        let mut programs = ProgramBuilder::new();
        let mut node = llm_node(vec![]);
        node.program = programs
            .node(None, &[PromptItem::Seg(view)], 0, 0, &store)
            .unwrap();
        node.request = Some(LlmRequestSpec::raw_messages(None, None, None));
        let mut graph = graph(vec![("a", node)]);
        graph.programs = programs.finish();
        let store: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());

        let materializer = crate::graph::materialize::SegmentItemsMaterializer::new(store.clone());
        materializer.prepare_graph(&graph);
        let node = graph.nodes["a"].as_llm().unwrap();
        let flat_prompt = materializer
            .build(&graph, node, Default::default())
            .unwrap();
        let mut general_prompt = materializer
            .build(&graph, node, Default::default())
            .unwrap();
        let variant =
            crate::graph::materialize::GraphPromptVariant::prepare(&graph, store.as_ref(), None)
                .unwrap();
        assert!(general_prompt.apply_variant(&variant).unwrap());

        let verbatim = Bytes::from_static(br#"[{ "role" : "user", "content" : "x" }]"#);
        assert_eq!(
            flat_prompt.message_array().unwrap(),
            verbatim,
            "flat route renders the compiled wires verbatim"
        );
        assert_eq!(
            general_prompt.message_array().unwrap(),
            verbatim,
            "without a marker the general route's variant keeps the original bytes"
        );

        // With a marker, the general route splices it into the effective
        // content token of the original bytes; the flat route does not.
        let mut marked_prompt = materializer
            .build(&graph, node, Default::default())
            .unwrap();
        let marked = crate::graph::materialize::GraphPromptVariant::prepare(
            &graph,
            store.as_ref(),
            Some(("m:", "user")),
        )
        .unwrap();
        assert!(marked_prompt.apply_variant(&marked).unwrap());
        assert_eq!(
            marked_prompt.message_array().unwrap(),
            Bytes::from_static(br#"[{ "role" : "user", "content" : "m:x" }]"#),
            "the marked variant edits only the content token of the original bytes"
        );
    }

    /// Records every dispatch and returns a Completed reply.
    #[derive(Default)]
    struct RecordingSink {
        calls: RefCell<Vec<(String, usize, Option<usize>)>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for RecordingSink {
        async fn dispatch(
            &self,
            node_id: &str,
            messages: crate::graph::materialize::GraphPrompt,
            max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            on_first_token();
            self.calls.borrow_mut().push((
                node_id.to_string(),
                messages.counts()?.messages.try_into()?,
                max_tokens,
            ));
            Ok(GraphReply {
                message: None,
                wire: Some(Bytes::from_static(b"ok")),
                status: GraphReplyStatus::Completed,
                completion_evidence: None,
            })
        }
    }

    struct ProviderFailureSink;

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for ProviderFailureSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            Err(TraceError::ProviderFailure.into())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn typed_provider_failure_follows_flat_node_policy() {
        let aborting: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
            Rc::new(ProviderFailureSink),
            Rc::new(StubMaterializer),
            Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
            Rc::new(crate::graph::policy::AbortTraceNodeFailurePolicy),
        );
        assert_eq!(
            aborting
                .run(
                    one_node_plan("aborting"),
                    Phase::Profiling,
                    &FlatAbort::new()
                )
                .await,
            Err(TraceError::ProviderFailure)
        );
        let continuing: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
            Rc::new(ProviderFailureSink),
            Rc::new(StubMaterializer),
            Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
            Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
        );
        assert_eq!(
            continuing
                .run(
                    one_node_plan("continuing"),
                    Phase::Profiling,
                    &FlatAbort::new()
                )
                .await,
            Ok(TraceCompletion::Exhausted)
        );
    }

    /// Yields one message regardless of node, so `run` has something to dispatch.
    struct StubMaterializer;

    impl PromptMaterializer for StubMaterializer {
        fn build(
            &self,
            _graph: &GraphRecord,
            _node: &LlmNode,
            inputs: crate::graph::channel_store::ChannelSnapshot,
        ) -> std::result::Result<crate::graph::materialize::GraphPrompt, crate::dataset::DatasetError>
        {
            use aiperf_core::segment_store::SegmentStore;
            let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
            let handle = store.intern_raw(Bytes::from_static(
                br#"{"role":"user","content":"fixture"}"#,
            ))?;
            let mut programs = aiperf_core::segment_store::program::ProgramBuilder::new();
            let mut node = _node.clone();
            node.program = programs.node(
                None,
                &[aiperf_core::segment_store::program::PromptItem::Seg(
                    store.view(handle)?,
                )],
                0,
                0,
                &store,
            )?;
            let graph = GraphRecord {
                programs: programs.finish(),
                ..GraphRecord::default()
            };
            crate::graph::materialize::SegmentItemsMaterializer::new(Arc::new(
                store.freeze().unwrap(),
            ))
            .build(&graph, &node, inputs)
        }
    }

    struct WaitingPolicy {
        release: Notify,
        outcome: u8,
    }

    #[async_trait(?Send)]
    impl NodeDispatchPolicy for WaitingPolicy {
        async fn admit(
            &self,
            info: &NodeDispatchInfo,
        ) -> std::result::Result<Box<dyn crate::graph::policy::NodeDispatchPermit>, GraphPolicyError>
        {
            self.release.notified().await;
            match self.outcome {
                1 => Err(GraphPolicyError::StoppedByCondition),
                2 => Err(GraphPolicyError::Other("fixture policy error".into())),
                _ => {
                    crate::graph::policy::NoopNodeDispatchPolicy
                        .admit(info)
                        .await
                }
            }
        }
    }

    struct PublishingSink {
        variant: crate::graph::materialize::GraphPromptVariant,
        calls: Cell<usize>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for PublishingSink {
        fn publish_request(
            &self,
            _node_id: &str,
            mut request: crate::graph::materialize::MaterializedGraphRequest,
            context: Option<&crate::graph::sink::GraphDispatchContext>,
        ) -> crate::graph::materialize::MaterializedGraphRequest {
            // The actor publishes with the trace's dispatch context: validate
            // its contents.
            let context = context.expect("flat dispatch publishes with the trace context");
            assert_eq!(context.phase, Phase::Profiling);
            assert_eq!(context.trace_subphase, TraceSubphase::Profiling);
            assert_eq!(context.trace_instance.as_str(), "flat-census");
            assert!(request.prompt.apply_variant(&self.variant).unwrap());
            request
        }

        async fn dispatch(
            &self,
            _node_id: &str,
            messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            messages.validate_publication()?;
            let messages: serde_json::Value = serde_json::from_slice(&messages.message_array()?)?;
            assert_eq!(messages[0]["content"][0]["text"], "marker");
            self.calls.set(self.calls.get() + 1);
            Ok(GraphReply::from_text("ok".into()))
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn flat_pending_policy_census_retains_publication_until_every_exit() {
        use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
        use aiperf_core::host_probe::memory_footprint::MemoryTracker;
        use aiperf_core::segment_store::SegmentStore;
        use aiperf_core::segment_store::program::PromptItem;
        use std::task::Poll;

        // Full-array composition is valid, but neither segment is a message.
        // This forces exceptional canonical backing rather than a static variant.
        for outcome in 0..5 {
            let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
            let items = [
                br#"{"role":"user","content":["x""#.as_slice(),
                br#""y"]}"#.as_slice(),
            ]
            .into_iter()
            .map(|bytes| {
                let handle = store.intern_raw(Bytes::from_static(bytes)).unwrap();
                PromptItem::Seg(store.view(handle).unwrap())
            })
            .collect::<Vec<_>>();
            let (programs, ids) =
                crate::graph::materialize::archived_fixture_programs(&[items], &store);
            let mut plan = one_node_plan("flat-census");
            let node = Arc::make_mut(&mut plan.graph.nodes).get_mut("n0").unwrap();
            let ExecutableGraphNode::Llm(node) = node else {
                panic!("fixture is an LLM node");
            };
            node.program = ids[0];
            plan.graph.programs = programs;
            assert!(is_flat_graph(&plan.graph));
            let store: Arc<dyn SegmentStore> = Arc::new(store.freeze().unwrap());
            let sink = Rc::new(PublishingSink {
                variant: crate::graph::materialize::GraphPromptVariant::prepare(
                    &plan.graph,
                    store.as_ref(),
                    Some(("marker\n", "user")),
                )
                .unwrap(),
                calls: Cell::new(0),
            });
            let policy = Rc::new(WaitingPolicy {
                release: Notify::new(),
                outcome,
            });
            let actor = FlatGraphActor::new(
                sink.clone(),
                Rc::new(crate::graph::materialize::SegmentItemsMaterializer::new(
                    store,
                )),
                policy.clone(),
                Rc::new(crate::graph::policy::AbortTraceNodeFailurePolicy),
            );
            let abort = FlatAbort::new();
            let mut run = Box::pin(actor.run(plan, Phase::Profiling, &abort));
            let first =
                std::future::poll_fn(|cx| Poll::Ready(std::future::Future::poll(run.as_mut(), cx)))
                    .await;
            assert!(first.is_pending());
            assert_eq!(sink.calls.get(), 0);
            let retained = abort.memory_footprint();
            assert!(
                retained.components.iter().any(|row| {
                    row.name == "graph.prompt.publication_owner" && row.elements == 1
                })
            );
            let mut tracker = MemoryTracker::default();
            tracker.inline_value("root", abort.as_ref());
            abort.record_memory(&mut tracker);
            abort.record_memory(&mut tracker);
            let twice = tracker.finish();
            assert_eq!(twice.components, retained.components);
            assert_eq!(twice.shared_objects, retained.shared_objects);
            match outcome {
                3 => abort.trip(),
                4 => {} // Drop a pending future without polling cancellation.
                _ => policy.release.notify_one(),
            }
            if outcome != 4 {
                let result = run.as_mut().await;
                assert_eq!(result.is_err(), outcome == 2);
            }
            drop(run);
            assert!(abort.published_prompt.borrow().is_none());
            assert!(
                !abort
                    .memory_footprint()
                    .components
                    .iter()
                    .any(|row| { row.name == "graph.prompt.publication_owner" })
            );
            assert_eq!(sink.calls.get(), usize::from(outcome == 0));
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn flat_actor_dispatches_the_single_node_once() {
        let sink = Rc::new(RecordingSink::default());
        let actor: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
            sink.clone(),
            Rc::new(StubMaterializer),
            Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
            Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
        );
        let abort = FlatAbort::new();
        actor
            .run(one_node_plan("t-1"), Phase::Profiling, &abort)
            .await
            .unwrap();

        let calls = sink.calls.borrow();
        assert_eq!(calls.len(), 1, "exactly one dispatch");
        assert_eq!(calls[0].0, "n0");
        assert_eq!(calls[0].1, 1, "one materialized message");
        assert_eq!(calls[0].2, Some(4), "node.max_tokens forwarded");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn flat_actor_treats_exhausted_root_cap_as_clean_trace_end() {
        use crate::timing::{RunState, StopChecker, StopConfig};

        let sink = Rc::new(RecordingSink::default());
        let budget = crate::graph::policy::GraphRequestBudget::new(1);
        let policy = Rc::new(crate::graph::policy::StopConditionNodePolicy::new(
            Arc::new(StopChecker::new(&StopConfig {
                total_expected_requests: Some(1),
                ..StopConfig::default()
            })),
            RunState::default().into_shared(),
            Rc::new(aiperf_core::clock::SimClock::new()),
            crate::graph::policy::DagChildTruncationLedger::default(),
            Some(budget.clone()),
            None,
        ));
        let actor: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
            sink.clone(),
            Rc::new(StubMaterializer),
            policy,
            Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
        );
        let abort = FlatAbort::new();
        assert_eq!(
            actor
                .run(one_node_plan("first"), Phase::Profiling, &abort)
                .await
                .unwrap(),
            TraceCompletion::Exhausted
        );
        assert_eq!(budget.issued(), 1);
        assert_eq!(
            actor
                .run(one_node_plan("second"), Phase::Profiling, &abort)
                .await
                .unwrap(),
            TraceCompletion::Exhausted,
            "cap refusal must not abort the phase"
        );
        assert_eq!(sink.calls.borrow().len(), 1);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn pre_tripped_abort_skips_dispatch() {
        let sink = Rc::new(RecordingSink::default());
        let actor: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
            sink.clone(),
            Rc::new(StubMaterializer),
            Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
            Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
        );
        let abort = FlatAbort::new();
        abort.trip();
        actor
            .run(one_node_plan("t-1"), Phase::Profiling, &abort)
            .await
            .unwrap();
        assert_eq!(
            sink.calls.borrow().len(),
            0,
            "tripped abort dispatches nothing"
        );
    }

    #[derive(Default)]
    struct CancellationRaceSink {
        started: Cell<bool>,
        started_wake: Notify,
        ready: Cell<bool>,
        wake: Notify,
        completed: Cell<bool>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for CancellationRaceSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            self.started.set(true);
            self.started_wake.notify_one();
            while !self.ready.get() {
                self.wake.notified().await;
            }
            self.completed.set(true);
            Ok(GraphReply::cancelled())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn ready_dispatch_finishes_before_a_simultaneous_abort() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let sink = Rc::new(CancellationRaceSink::default());
                let actor: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
                    sink.clone(),
                    Rc::new(StubMaterializer),
                    Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
                    Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
                );
                let abort = FlatAbort::new();
                let task = tokio::task::spawn_local({
                    let abort = abort.clone();
                    async move { actor.run(one_node_plan("t-1"), Phase::Profiling, &abort).await }
                });
                sink.started_wake.notified().await;
                assert!(sink.started.get());

                sink.ready.set(true);
                sink.wake.notify_one();
                abort.trip();

                task.await.unwrap().unwrap();
                assert!(
                    sink.completed.get(),
                    "a completed dispatch must not be dropped when cancellation arrives at the same instant"
                );
            })
            .await;
    }

    #[derive(Debug, PartialEq, Eq)]
    struct RequestFields {
        tools: Option<Bytes>,
        model: Option<String>,
        additional_body: Option<Bytes>,
    }

    #[derive(Default)]
    struct RequestFieldsSink(RefCell<Vec<RequestFields>>);

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for RequestFieldsSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            _on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            panic!("request fields must reach the typed dispatch seam")
        }

        async fn dispatch_request(
            &self,
            _node_id: &str,
            request: crate::graph::materialize::MaterializedGraphRequest,
            on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            self.0.borrow_mut().push(RequestFields {
                tools: request.tools,
                model: request.model,
                additional_body: request.additional_body,
            });
            on_first_token();
            Ok(GraphReply {
                message: None,
                wire: Some(Bytes::from_static(
                    br#"{"role":"assistant","content":"ok"}"#,
                )),
                status: GraphReplyStatus::Completed,
                completion_evidence: None,
            })
        }
    }

    /// Drive the actual flat and general executors, not two direct calls to
    /// their shared materializer, so a request-reconstruction regression fails.
    fn request_fields_from_executor(
        is_flat: bool,
        body: Bytes,
    ) -> (Option<String>, Vec<RequestFields>) {
        use crate::graph::executor::{ExecutorFlags, TraceExecutor};
        use aiperf_core::clock::driver::drive_sim;
        use aiperf_core::clock::sim_clock::SimClock;
        use aiperf_core::model::graph::model::{ChannelSpec, LlmRequestSpec, StaticEdge};
        use aiperf_core::segment_store::SegmentStore;
        use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
        let mut store = aiperf_core::segment_store::LayeredSegmentBuilder::new();
        let tools = store
            .intern_raw(Bytes::from_static(
                br#"[{"type":"function","function":{"name":"lookup"}}]"#,
            ))
            .unwrap();
        let body = store.intern_raw(body).unwrap();
        let message = store
            .intern_raw(Bytes::from_static(
                br#"{"role":"user","content":"fixture"}"#,
            ))
            .unwrap();
        let mut programs = ProgramBuilder::new();
        let prompt = programs
            .node(
                None,
                &[PromptItem::Seg(store.view(message).unwrap())],
                0,
                0,
                &store,
            )
            .unwrap();
        let materializer = Rc::new(crate::graph::materialize::SegmentItemsMaterializer::new(
            Arc::new(store.freeze().unwrap()),
        ));
        let mut plan = one_node_plan("request-fields");
        plan.graph.programs = programs.finish();
        let node = Arc::make_mut(&mut plan.graph.nodes)
            .get_mut("n0")
            .unwrap()
            .as_llm_mut()
            .unwrap();
        node.program = prompt;
        node.request = Some(LlmRequestSpec::new(
            Some(tools),
            Some("authored/model".into()),
            Some(body),
        ));
        Arc::make_mut(&mut plan.graph.state).insert(
            "out".into(),
            ChannelSpec {
                unused_output: true,
                ..Default::default()
            },
        );
        plan.graph.edges.push(StaticEdge {
            source: START_NODE_ID.into(),
            target: "n0".into(),
            delay_after_predecessor_us: None,
            min_start_delay_us: None,
            delay_after_predecessor_start_us: None,
            delay_after_predecessor_first_token_us: None,
        });
        assert!(is_flat_graph(&plan.graph));
        let sink = Rc::new(RequestFieldsSink::default());
        let observed = sink.clone();
        let failure = Rc::new(RefCell::new(None));
        let result = failure.clone();
        drive_sim(Rc::new(SimClock::new()), move |handle| async move {
            if is_flat {
                let actor = FlatGraphActor::new(
                    sink,
                    materializer,
                    Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
                    Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
                );
                *result.borrow_mut() = actor
                    .run(plan, Phase::Profiling, &FlatAbort::new())
                    .await
                    .err()
                    .map(|error| error.to_string());
            } else {
                let executor = TraceExecutor::new(
                    Rc::new(plan.graph),
                    materializer,
                    sink,
                    handle.clone(),
                    ExecutorFlags::default(),
                )
                .unwrap();
                let context = executor.build_context(plan.trace).unwrap();
                executor.schedule_entries(&context);
                handle.wait_idle().await;
                // Execution errors live on the context. `result()` instead
                // requests a channel snapshot, which this unread-output plan
                // deliberately elides and therefore cannot expose.
                *result.borrow_mut() = context.abort.borrow().as_ref().map(ToString::to_string);
            }
        });
        let fields = std::mem::take(&mut *observed.0.borrow_mut());
        let failure = failure.borrow_mut().take();
        (failure, fields)
    }

    #[test]
    fn flat_and_general_dispatch_preserve_lowered_request_fields() {
        let body = Bytes::from_static(br#"{ "temperature": 0.25 }"#);
        let (flat_failed, flat) = request_fields_from_executor(true, body.clone());
        let (general_failed, general) = request_fields_from_executor(false, body.clone());
        assert!(flat_failed.is_none(), "flat: {flat_failed:?}");
        assert!(general_failed.is_none(), "general: {general_failed:?}");
        assert_eq!(flat, general);
        assert_eq!(
            flat,
            vec![RequestFields {
                tools: Some(Bytes::from_static(
                    br#"[{"type":"function","function":{"name":"lookup"}}]"#
                )),
                model: Some("authored/model".into()),
                additional_body: Some(body),
            }]
        );
    }

    #[test]
    fn flat_and_general_refuse_protected_additional_body_before_dispatch() {
        let body = Bytes::from_static(br#"{"messages":[]}"#);
        for is_flat in [true, false] {
            let (failed, fields) = request_fields_from_executor(is_flat, body.clone());
            let reason = failed.expect("protected request fields must not be accepted");
            assert!(
                reason.contains("may not override protected request field \"messages\""),
                "flat={is_flat}: {reason}"
            );
            assert!(fields.is_empty(), "invalid body must never reach the sink");
        }
    }

    /// Captures the streaming flag handed to the typed dispatch seam, then
    /// completes normally.
    #[derive(Default)]
    struct StreamingCaptureSink {
        seen: RefCell<Vec<bool>>,
    }

    #[async_trait(?Send)]
    impl GraphSink<OpenAiChatMessage> for StreamingCaptureSink {
        async fn dispatch(
            &self,
            _node_id: &str,
            _messages: crate::graph::materialize::GraphPrompt,
            _max_tokens: Option<usize>,
            on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            on_first_token();
            Ok(GraphReply {
                message: None,
                wire: Some(Bytes::from_static(b"ok")),
                status: GraphReplyStatus::Completed,
                completion_evidence: None,
            })
        }

        async fn dispatch_request_with_context(
            &self,
            _node_id: &str,
            request: crate::graph::materialize::MaterializedGraphRequest,
            _context: &GraphDispatchContext,
            _options: crate::graph::sink::GraphDispatchOptions,
            on_first_token: &dyn Fn(),
        ) -> Result<GraphReply<OpenAiChatMessage>> {
            self.seen.borrow_mut().push(request.streaming);
            on_first_token();
            Ok(GraphReply {
                message: None,
                wire: Some(Bytes::from_static(b"ok")),
                status: GraphReplyStatus::Completed,
                completion_evidence: None,
            })
        }
    }

    /// The flat actor must hand the node's actual streaming flag
    /// to the typed dispatch seam.
    #[tokio::test(flavor = "current_thread")]
    async fn flat_dispatch_retains_node_streaming_flag() {
        for streaming in [false, true] {
            let sink = Rc::new(StreamingCaptureSink::default());
            let actor: FlatGraphActor<OpenAiChatMessage> = FlatGraphActor::new(
                sink.clone(),
                Rc::new(StubMaterializer),
                Rc::new(crate::graph::policy::NoopNodeDispatchPolicy),
                Rc::new(crate::graph::policy::ResilientNodeFailurePolicy),
            );
            let mut plan = one_node_plan("t-1");
            let Some(ExecutableGraphNode::Llm(node)) =
                Arc::make_mut(&mut plan.graph.nodes).values_mut().next()
            else {
                panic!("single-node plan");
            };
            node.streaming = streaming;
            actor
                .run(plan, Phase::Profiling, &FlatAbort::new())
                .await
                .unwrap();
            assert_eq!(
                sink.seen.borrow().as_slice(),
                &[streaming],
                "dispatch must retain the node's streaming flag"
            );
        }
    }
}
