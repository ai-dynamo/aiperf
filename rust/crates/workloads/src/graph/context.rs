// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Per-trace mutable state and node-result shapes.
//!
//! The mutable fields are interior-mutable (`RefCell`) so every fire task (each
//! holding an `Rc<TraceContext>`) shares them lock-free — one trace's tasks all
//! run on a single thread, so no synchronization is needed on the hot path.

use crate::graph::channel_store::VersionedChannelStore;
use crate::graph::errors::TraceError;
use crate::graph::materialize::GraphPrompt;
use aiperf_core::model::graph::model::TraceRecord;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet};
use std::rc::Rc;
use tokio::sync::Notify;

use crate::graph::execution::{TraceCompletion, TraceCompletionEvidence};

/// Successful control directive returned after a node publishes its output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum NodeExecutionResult {
    /// Schedule the node's ordinary terminal successors.
    #[default]
    Continue,
    /// Complete the trace successfully without scheduling successors.
    CompleteTrace {
        /// Optional domain-owned fact explaining the completion.
        evidence: Option<TraceCompletionEvidence>,
    },
}

/// Callback run when truncation latches; see `TraceContext::set_truncation_observer`.
pub(crate) type TruncationObserver = Rc<dyn Fn(&TraceContext)>;

/// What a parked node is waiting for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ParkedOn {
    /// Its declared input channels.
    Inputs,
    /// The dispatch, first-token and completion events of its in-edge sources.
    InEdgeEvents,
}

/// Removes a node from the parked set when its pure wait ends.
pub(crate) struct ParkGuard<'a> {
    ctx: &'a TraceContext,
    node_id: String,
}

impl Drop for ParkGuard<'_> {
    fn drop(&mut self) {
        self.ctx.parked_nodes.borrow_mut().remove(&self.node_id);
    }
}

/// Per-trace mutable state passed into every node's fire path.
pub struct TraceContext {
    pub trace: TraceRecord,
    /// `Arc<str>` copy of `trace.id`, derived once here so workers can emit an
    /// ordered issue fact by cloning a pointer instead of reallocating per node.
    pub trace_id: std::sync::Arc<str>,
    pub store: Rc<VersionedChannelStore>,
    /// Exact ready/active prompt owners, removed by each node future's lease.
    published_prompts: RefCell<BTreeMap<Rc<str>, GraphPrompt>>,
    pub scheduled_node_ids: RefCell<HashSet<String>>,
    /// Node ids that finished firing. The cycle guard uses this to distinguish
    /// an in-flight re-schedule (AND-fan-in dedup) from re-entering a completed
    /// node (a genuine cycle).
    pub completed_node_ids: RefCell<HashSet<String>>,
    pub node_finish_wall_us: RefCell<BTreeMap<String, f64>>,
    pub node_dispatch_wall_us: RefCell<BTreeMap<String, f64>>,
    pub node_first_token_wall_us: RefCell<BTreeMap<String, f64>>,
    /// Woken whenever a node lifecycle event a pre-gate waiter re-checks
    /// resolves: a first token, a dispatch instant, a node finish, or a stop
    /// latch. Successors gated on a predecessor event park here and re-check.
    node_event_notify: Rc<Notify>,
    /// Count of window extensions that added in-edges to this trace's adjacency.
    /// A node reads it before scanning its in-edges and compares it again just
    /// before it commits to a dispatch, so an edge admitted in between is
    /// scanned too instead of being accepted and ignored.
    adjacency_epoch: Cell<u64>,
    /// Node futures scheduled for this trace that have not yet returned. Part
    /// of the stall ledger: a trace can only be stalled when every one of them
    /// is parked (see [`Self::park`]); a node that is sleeping on a firing gate,
    /// waiting for admission, or awaiting a dispatched request is not parked,
    /// and is pending work that can still produce an event.
    live_nodes: RefCell<std::collections::BTreeSet<String>>,
    /// Live node futures currently parked in a pure wait for an event another
    /// node must produce, by node id.
    parked_nodes: RefCell<BTreeMap<String, ParkedOn>>,
    /// Runs when truncation latches, before any waiter is woken, so the executor
    /// can name the parked nodes the cutoff found already deadlocked.
    truncation_observer: RefCell<Option<TruncationObserver>>,
    /// Parked nodes that were already deadlocked, with or without the cutoff,
    /// when truncation latched. Empty unless stall detection is on.
    stalled_at_cutoff: RefCell<Vec<crate::graph::errors::StalledNode>>,
    /// First trace-stop error observed; makes the run halt.
    pub abort: RefCell<Option<TraceError>>,
    /// Successful trace completion carried through placement to composition.
    pub completion: Cell<TraceCompletion>,
    /// Wakes outstanding node futures when fail-fast aborts the trace.
    abort_notify: Rc<Notify>,
    /// True once a stop condition refused one of this trace's nodes.
    ///
    /// A refusal ends the trace successfully with fewer nodes than the plan
    /// declared; it is neither an abort nor a node-chosen completion. It is
    /// kept out of [`Self::is_stopped`] on purpose: that predicate also gates
    /// post-dispatch recording, and folding truncation into it would drop the
    /// terminal record of a request already in flight.
    truncated: Cell<bool>,
    /// Wakes parked schedulers and pre-dispatch waiters on truncation.
    truncation_notify: Rc<Notify>,
    /// Wakes outstanding node futures when a node completes the trace.
    completion_notify: Rc<Notify>,
}

impl aiperf_core::host_probe::memory_footprint::MemoryFootprintSource for TraceContext {
    fn record_memory(
        &self,
        tracker: &mut aiperf_core::host_probe::memory_footprint::MemoryTracker,
    ) {
        self.trace.record_memory(tracker);
        if tracker.enter_shared(&self.trace_id) {
            tracker.shared_bytes("graph.context.trace_id", self.trace_id.as_bytes());
        }
        if tracker.enter_local(&self.store) {
            tracker.inline_value("graph.context.channels_owner", self.store.as_ref());
            self.store.record_memory(tracker);
        }
        let published = self.published_prompts.borrow();
        tracker.btree("graph.context.published_prompts", &published);
        for (node, prompt) in published.iter() {
            if tracker.enter_local(node) {
                tracker.shared_bytes("graph.context.published_node", node.as_bytes());
            }
            prompt.record_worker_scope_memory(tracker);
        }
        drop(published);
        for (name, values) in [
            ("graph.context.scheduled", &self.scheduled_node_ids),
            ("graph.context.completed", &self.completed_node_ids),
        ] {
            let values = values.borrow();
            tracker.table(
                name,
                values.len(),
                values.capacity(),
                std::mem::size_of::<String>(),
            );
            for key in values.iter() {
                tracker.string("graph.context.node_key", key);
            }
        }
        for (name, values) in [
            ("graph.context.finish_times", &self.node_finish_wall_us),
            ("graph.context.dispatch_times", &self.node_dispatch_wall_us),
            (
                "graph.context.first_token_times",
                &self.node_first_token_wall_us,
            ),
        ] {
            let values = values.borrow();
            tracker.btree(name, &values);
            for key in values.keys() {
                tracker.string("graph.context.time_key", key);
            }
        }
        for (name, notify) in [
            ("graph.context.node_event_notify", &self.node_event_notify),
            ("graph.context.abort_notify", &self.abort_notify),
            ("graph.context.completion_notify", &self.completion_notify),
        ] {
            if tracker.enter_local(notify) {
                tracker.inline_value(name, notify.as_ref());
                tracker.unknown(&format!("{name}.waiters"));
            }
        }
        if self.abort.borrow().is_some() {
            tracker.unknown("graph.context.abort_error");
        }
        // The stall ledger: live and parked node ids, the cutoff result, and the
        // truncation observer (an opaque closure, so only its presence is noted).
        let live = self.live_nodes.borrow();
        tracker.table(
            "graph.context.live_nodes",
            live.len(),
            live.len(),
            std::mem::size_of::<String>(),
        );
        for key in live.iter() {
            tracker.string("graph.context.live_node_key", key);
        }
        drop(live);
        let parked = self.parked_nodes.borrow();
        tracker.btree("graph.context.parked_nodes", &parked);
        for key in parked.keys() {
            tracker.string("graph.context.parked_node_key", key);
        }
        drop(parked);
        let stalled = self.stalled_at_cutoff.borrow();
        tracker.table(
            "graph.context.stalled_at_cutoff",
            stalled.len(),
            stalled.capacity(),
            std::mem::size_of::<crate::graph::errors::StalledNode>(),
        );
        for node in stalled.iter() {
            tracker.string("graph.context.stalled_node", &node.node);
            tracker.vector("graph.context.stalled_awaiting_slots", &node.awaiting);
            for awaiting in &node.awaiting {
                tracker.string("graph.context.stalled_awaiting", awaiting);
            }
        }
        drop(stalled);
        if self.truncation_observer.borrow().is_some() {
            tracker.unknown("graph.context.truncation_observer");
        }
    }
}

/// Scope registration for a ready prompt, including firing and policy delays.
/// The registry never owns the lease, so cancellation cannot create a cycle.
pub(crate) struct PublishedPromptLease {
    context: Rc<TraceContext>,
    node: Rc<str>,
}

impl PublishedPromptLease {
    pub(crate) fn replace(&self, prompt: &GraphPrompt) {
        if let Some(retained) = self
            .context
            .published_prompts
            .borrow_mut()
            .get_mut(self.node.as_ref())
        {
            *retained = prompt.clone();
        }
    }
}

impl Drop for PublishedPromptLease {
    fn drop(&mut self) {
        self.context
            .published_prompts
            .borrow_mut()
            .remove(self.node.as_ref());
    }
}

impl TraceContext {
    pub(crate) fn retain_prompt(
        self: &Rc<Self>,
        node: &str,
        prompt: &GraphPrompt,
    ) -> PublishedPromptLease {
        let node: Rc<str> = Rc::from(node);
        self.published_prompts
            .borrow_mut()
            .insert(node.clone(), prompt.clone());
        PublishedPromptLease {
            context: self.clone(),
            node,
        }
    }

    pub fn new(trace: TraceRecord, store: Rc<VersionedChannelStore>) -> Rc<Self> {
        let trace_id: std::sync::Arc<str> = std::sync::Arc::from(trace.id.as_str());
        Rc::new(TraceContext {
            trace,
            trace_id,
            store,
            published_prompts: RefCell::new(BTreeMap::new()),
            scheduled_node_ids: RefCell::new(HashSet::new()),
            completed_node_ids: RefCell::new(HashSet::new()),
            node_finish_wall_us: RefCell::new(BTreeMap::new()),
            node_dispatch_wall_us: RefCell::new(BTreeMap::new()),
            node_first_token_wall_us: RefCell::new(BTreeMap::new()),
            node_event_notify: Rc::new(Notify::new()),
            adjacency_epoch: Cell::new(0),
            live_nodes: RefCell::new(std::collections::BTreeSet::new()),
            parked_nodes: RefCell::new(BTreeMap::new()),
            truncation_observer: RefCell::new(None),
            stalled_at_cutoff: RefCell::new(Vec::new()),
            abort: RefCell::new(None),
            completion: Cell::new(TraceCompletion::Exhausted),
            abort_notify: Rc::new(Notify::new()),
            truncated: Cell::new(false),
            truncation_notify: Rc::new(Notify::new()),
            completion_notify: Rc::new(Notify::new()),
        })
    }

    /// Signal that a node lifecycle event a pre-gate waiter re-checks just
    /// resolved. Callers must update the backing state
    /// (`node_first_token_wall_us`, `node_dispatch_wall_us`,
    /// `node_finish_wall_us` or `completed_node_ids`) BEFORE calling this, so a
    /// woken waiter's re-check succeeds.
    pub fn notify_node_event(&self) {
        self.node_event_notify.notify_waiters();
    }

    /// A node future was scheduled and is now live.
    pub(crate) fn node_started(&self, node_id: &str) {
        self.live_nodes.borrow_mut().insert(node_id.to_string());
    }

    /// A live node future returned (or unwound).
    pub(crate) fn node_returned(&self, node_id: &str) {
        self.live_nodes.borrow_mut().remove(node_id);
    }

    /// Number of nodes currently parked in a pure wait.
    pub(crate) fn parked_len(&self) -> usize {
        self.parked_nodes.borrow().len()
    }

    /// Ids of the live node futures (scheduled, not yet returned).
    pub(crate) fn live_node_ids(&self) -> Vec<String> {
        self.live_nodes.borrow().iter().cloned().collect()
    }

    /// Install the observer that runs when truncation latches.
    pub(crate) fn set_truncation_observer(&self, observer: TruncationObserver) {
        *self.truncation_observer.borrow_mut() = Some(observer);
    }

    pub(crate) fn record_stalled_at_cutoff(&self, stalled: Vec<crate::graph::errors::StalledNode>) {
        *self.stalled_at_cutoff.borrow_mut() = stalled;
    }

    /// The parked nodes that were already deadlocked when a cutoff truncated this
    /// trace (empty for a trace that was not truncated or had none). A valid
    /// cutoff stays a success; this only names what it found.
    #[must_use]
    pub fn stalled_at_cutoff(&self) -> Vec<crate::graph::errors::StalledNode> {
        self.stalled_at_cutoff.borrow().clone()
    }

    /// Live node futures (scheduled, not yet returned).
    pub(crate) fn live_nodes(&self) -> usize {
        self.live_nodes.borrow().len()
    }

    /// Register `node_id` as parked in a pure wait until the guard drops.
    pub(crate) fn park(&self, node_id: &str, on: ParkedOn) -> ParkGuard<'_> {
        self.parked_nodes
            .borrow_mut()
            .insert(node_id.to_string(), on);
        ParkGuard {
            ctx: self,
            node_id: node_id.to_string(),
        }
    }

    /// The parked nodes with what each is parked on, in node-id order.
    pub(crate) fn parked_snapshot(&self) -> Vec<(String, ParkedOn)> {
        self.parked_nodes
            .borrow()
            .iter()
            .map(|(node_id, on)| (node_id.clone(), *on))
            .collect()
    }

    /// The adjacency epoch a node's in-edge scan is valid for.
    #[must_use]
    pub fn adjacency_epoch(&self) -> u64 {
        self.adjacency_epoch.get()
    }

    /// Record that a window extension added in-edges, so every node that has not
    /// committed to a dispatch re-scans its adjacency before it does.
    pub fn bump_adjacency_epoch(&self) {
        self.adjacency_epoch.set(self.adjacency_epoch.get() + 1);
    }

    /// Park until `node_id`'s first-token status resolves — either a first token
    /// was observed, the node finished, or the whole trace aborted. Registers
    /// for the wake-up before re-checking state, so a signal that lands between
    /// the check and the park cannot be lost.
    pub async fn await_first_token(&self, node_id: &str) {
        loop {
            let notified = self.node_event_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.node_first_token_wall_us.borrow().contains_key(node_id)
                || self.completed_node_ids.borrow().contains(node_id)
                || self.is_inactive()
            {
                return;
            }
            notified.await;
        }
    }

    /// Park until `node_id`'s dispatch instant is recorded, or until the trace
    /// cannot dispatch it.
    ///
    /// A `delay_after_predecessor_start_us` deadline is a function of this
    /// instant. A target can be scheduled by a differently-anchored sibling
    /// before this predecessor dispatches; reading the firing gate then would
    /// silently skip the missing deadline and release the target early.
    pub async fn await_dispatch(&self, node_id: &str) {
        loop {
            let notified = self.node_event_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.node_dispatch_wall_us.borrow().contains_key(node_id)
                || self.completed_node_ids.borrow().contains(node_id)
                || self.is_inactive()
            {
                return;
            }
            notified.await;
        }
    }

    /// Park until `node_id` has finished, or until the trace cannot run
    /// it.
    ///
    /// A completion-anchored deadline is a function of this instant. A target
    /// with a dispatch-anchored in-edge can be scheduled at dispatch time,
    /// before a completion-anchored predecessor finished, so the gate must not
    /// be read until every completion-anchored predecessor has finished.
    pub async fn await_node_finish(&self, node_id: &str) {
        loop {
            let notified = self.node_event_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.node_finish_wall_us.borrow().contains_key(node_id)
                || self.completed_node_ids.borrow().contains(node_id)
                || self.is_inactive()
            {
                return;
            }
            notified.await;
        }
    }

    /// Record a node's first-token wall time (first wins) and latch its
    /// first-token event, so successors gated on
    /// `delay_after_predecessor_first_token_us` unblock at the predecessor's
    /// first token rather than at its completion.
    pub fn set_first_token(&self, node_id: &str, wall_us: f64) {
        self.node_first_token_wall_us
            .borrow_mut()
            .entry(node_id.to_string())
            .or_insert(wall_us);
        self.notify_node_event();
    }

    /// Record the first trace-stop; later ones are ignored (first error wins).
    pub fn set_abort(&self, err: TraceError) {
        if self.completion.get().is_completed_by_node() {
            return;
        }
        let mut slot = self.abort.borrow_mut();
        if slot.is_none() {
            let reason = err.to_string();
            *slot = Some(err);
            drop(slot);
            self.store.abort_all(reason);
            self.notify_node_event();
            self.abort_notify.notify_waiters();
        }
    }

    /// Latch an explicit successful completion selected by a node.
    pub fn complete_by_node(&self, evidence: Option<TraceCompletionEvidence>) {
        if self.is_aborted() || self.completion.get().is_completed_by_node() {
            return;
        }
        self.completion
            .set(TraceCompletion::CompletedByNode { evidence });
        self.notify_node_event();
        self.completion_notify.notify_waiters();
    }

    /// Park until a node explicitly completes the trace.
    pub async fn await_completion(&self) {
        loop {
            if self.completion.get().is_completed_by_node() {
                return;
            }
            self.completion_notify.notified().await;
        }
    }

    /// Park until the trace abort latch is set.
    pub async fn await_abort(&self) {
        loop {
            if self.is_aborted() {
                return;
            }
            self.abort_notify.notified().await;
        }
    }

    /// True once a trace-stop has been recorded.
    pub fn is_aborted(&self) -> bool {
        self.abort.borrow().is_some()
    }

    /// True once either an error or explicit node completion stops the trace.
    pub fn is_stopped(&self) -> bool {
        self.is_aborted() || self.completion.get().is_completed_by_node()
    }

    /// True when no further node may be scheduled and no pre-dispatch waiter
    /// may keep waiting: an abort, a node-chosen completion, or a stop refusal.
    ///
    /// This is deliberately distinct from [`Self::is_stopped`], which also
    /// gates post-dispatch recording. A node whose request is already in flight
    /// when a sibling is refused must still record its terminal result.
    pub fn is_inactive(&self) -> bool {
        self.is_stopped() || self.truncated.get()
    }

    /// Latch the refusal that truncates this trace and wake every parked
    /// scheduler, input waiter and delay waiter.
    pub fn set_truncated(&self) {
        if self.truncated.get() || self.is_stopped() {
            return;
        }
        self.truncated.set(true);
        // Before waking anything: the parked set is still exactly as truncation
        // found it.
        let observer = self.truncation_observer.borrow().clone();
        if let Some(observer) = observer {
            observer(self);
        }
        self.notify_node_event();
        self.truncation_notify.notify_waiters();
    }

    /// True once a stop condition refused one of this trace's nodes.
    pub fn is_truncated(&self) -> bool {
        self.truncated.get()
    }

    /// Wait until this trace is truncated, without missing a latch that lands
    /// between the caller's check and this await.
    pub async fn await_truncation(&self) {
        loop {
            if self.truncated.get() {
                return;
            }
            let notified = self.truncation_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.truncated.get() {
                return;
            }
            notified.await;
        }
    }
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;

    #[test]
    fn context_inventory_counts_reserved_node_sets_and_channel_owner_once() {
        let channels = Rc::new(
            VersionedChannelStore::new(&BTreeMap::new(), &BTreeMap::new(), &BTreeMap::new())
                .unwrap(),
        );
        let context = TraceContext::new(
            TraceRecord {
                id: "inventory".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            channels,
        );
        context.scheduled_node_ids.borrow_mut().reserve(32);
        context
            .scheduled_node_ids
            .borrow_mut()
            .insert("pending".into());
        let report = context.memory_footprint();
        let row = report
            .components
            .iter()
            .find(|row| row.name == "graph.context.scheduled")
            .unwrap();
        assert_eq!(row.elements, 1);
        assert!(row.capacity >= 32);
        let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        context.record_memory(&mut tracker);
        context.record_memory(&mut tracker);
        let twice = tracker.finish();
        assert_eq!(report.shared_objects, twice.shared_objects);
        assert_eq!(
            twice
                .components
                .iter()
                .find(|row| row.name == "graph.context.channels_owner")
                .unwrap()
                .elements,
            1
        );
    }

    #[test]
    fn context_inventory_counts_the_stalled_ledger_awaiting_slot_buffers() {
        let channels = Rc::new(
            VersionedChannelStore::new(&BTreeMap::new(), &BTreeMap::new(), &BTreeMap::new())
                .unwrap(),
        );
        let context = TraceContext::new(
            TraceRecord {
                id: "stalled-ledger".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            channels,
        );
        let mut awaiting = Vec::with_capacity(16);
        awaiting.push("dispatch of \"a\"".to_string());
        context.record_stalled_at_cutoff(vec![crate::graph::errors::StalledNode {
            node: "x".into(),
            awaiting,
        }]);
        let report = context.memory_footprint();
        let row = report
            .components
            .iter()
            .find(|row| row.name == "graph.context.stalled_awaiting_slots")
            .expect("the awaiting slot buffer is inventoried");
        assert_eq!(row.elements, 1);
        assert!(
            row.capacity >= 16,
            "capacity {} counts the spare slots",
            row.capacity
        );
        assert!(
            row.accounted_bytes >= 16 * size_of::<String>() as u64,
            "accounted bytes {} cover capacity times the slot size",
            row.accounted_bytes
        );
    }

    #[test]
    fn dropping_ready_prompt_lease_removes_registry_owner_without_context_cycle() {
        let channels = Rc::new(
            VersionedChannelStore::new(&BTreeMap::new(), &BTreeMap::new(), &BTreeMap::new())
                .unwrap(),
        );
        let context = TraceContext::new(
            TraceRecord {
                id: "lease".into(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            channels,
        );
        let prompt = GraphPrompt::empty();
        let lease = context.retain_prompt("node", &prompt);
        assert_eq!(context.published_prompts.borrow().len(), 1);
        lease.replace(&prompt);
        drop(lease);
        assert!(context.published_prompts.borrow().is_empty());
        let lease = context.retain_prompt("node", &prompt);
        let weak = Rc::downgrade(&context);
        drop(context);
        assert!(weak.upgrade().is_some());
        drop(lease);
        assert!(weak.upgrade().is_none());
    }
}
