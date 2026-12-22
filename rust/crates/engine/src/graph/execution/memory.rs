// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Borrowed inventories of admitted graph worker and sink ownership roots.
//!
//! Two census scopes share these visitors:
//!
//! - the **root census** runs once on the
//!   coordinator reactor over the admitted [`GraphInputBundle`] — lowered
//!   plans/programs plus the shared segment arena — and is the only census
//!   that accounts those shared structures;
//! - a **worker census** ([`GraphWorkerBackend::record_worker_scope_memory`])
//!   runs on each worker's own reactor through the placement control channel
//!   and labels shared, root-owned structures instead of re-claiming them, so
//!   worker scopes never walk or double-count the root census's bytes.
//!
//! Every `RefCell` read goes through `try_borrow`: a census that races a
//! mutating trace task records an honest `*_busy` unknown owner rather than
//! panicking the benchmark for a diagnostic.

use super::*;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use aiperf_workloads::graph::request_identity;

// The tracker is plain data and crosses threads only as a finished,
// serialized-shape footprint; the placement census never moves a live tracker
// off the worker reactor that filled it.
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<MemoryTracker>();
};

/// Whether a worker census claims shared structures or labels them root-owned.
#[derive(Clone, Copy, PartialEq, Eq)]
enum WorkerSharedRoots {
    /// Standalone/test walk: claim everything reachable.
    Claim,
    /// Production worker census: shared structures belong to the root census.
    RootOwned,
}

fn store_memory(store: &Arc<dyn SegmentStore>, tracker: &mut MemoryTracker) {
    if tracker.enter_shared(store) {
        tracker.inline_value("graph.runtime.store_owner", store.as_ref());
        store.record_store_memory(tracker);
    }
}

fn strings(name: &str, values: &HashSet<String>, tracker: &mut MemoryTracker) {
    tracker.table(
        name,
        values.len(),
        values.capacity(),
        std::mem::size_of::<String>(),
    );
    for value in values {
        tracker.string(name, value);
    }
}

impl MemoryFootprintSource for PreparedNodeMetadata {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.btree(
            "graph.runtime.metadata.headers",
            self.extra_headers.as_ref(),
        );
        for (key, value) in self.extra_headers.iter() {
            tracker.string("graph.runtime.metadata.header_key", key);
            tracker.string("graph.runtime.metadata.header_value", value);
        }
        for bytes in [&self.request_tools, &self.request_extra_body]
            .into_iter()
            .flatten()
        {
            tracker.shared_bytes("graph.runtime.metadata.wire", bytes);
        }
        if tracker.enter_local(&self.envelopes) {
            tracker.inline_value(
                "graph.runtime.metadata.envelopes_owner",
                self.envelopes.as_ref(),
            );
            self.envelopes.record_memory(tracker);
        }
        if let Some(current) = &self.current_turn_messages {
            current.record_worker_scope_memory(tracker);
        }
        match self.compiled_inputs.try_borrow() {
            Ok(inputs) => {
                tracker.vector("graph.runtime.metadata.compiled_inputs", &inputs);
                for input in inputs.iter() {
                    if tracker.enter_local(input) {
                        tracker.inline_value(
                            "graph.runtime.metadata.compiled_input_owner",
                            input.as_ref(),
                        );
                        tracker.string("graph.runtime.metadata.compiled_model", &input.model);
                        // Source backing belongs to the sink/root census; this
                        // accounts the retained presentation's local ownership.
                        input.prompt.record_worker_scope_memory(tracker);
                        if tracker.enter_local(&input.body) {
                            tracker.inline_value(
                                "graph.runtime.metadata.compiled_body_owner",
                                input.body.as_ref(),
                            );
                            input.body.record_memory(tracker);
                        }
                    }
                }
            }
            Err(_) => tracker.unknown("graph.runtime.metadata.compiled_inputs_busy"),
        }
        self.parameters.record_memory(tracker);
    }
}

impl MemoryFootprintSource for EngineGraphSink {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.record_sink_memory(tracker, WorkerSharedRoots::Claim);
    }
}

impl EngineGraphSink {
    /// Worker-scope census of one live sink: identical walk except that
    /// shared, root-owned structures are labelled, not re-claimed — the
    /// segment store is accounted once by the root census, and each prompt
    /// variant's shared source arena and catalog are covered there and by
    /// the materializer's scoped walk.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        self.record_sink_memory(tracker, WorkerSharedRoots::RootOwned);
    }

    fn record_sink_memory(&self, tracker: &mut MemoryTracker, shared: WorkerSharedRoots) {
        self.request_ids.record_memory(tracker);
        tracker.string("graph.runtime.sink.trace_id", &self.trace_id);
        if let Some(identity) = &self.request_identity {
            tracker.string("graph.runtime.sink.request_identity", identity);
        }
        tracker.string("graph.runtime.sink.model", &self.model);
        self.reports.record_memory(tracker);
        if let Some(marker) = &self.cache_bust_marker {
            tracker.string("graph.runtime.sink.cache_bust_marker", marker);
        }
        match self.nodes.try_borrow() {
            Ok(nodes) => {
                tracker.hash_map("graph.runtime.sink.nodes", &nodes);
                for (key, bound) in nodes.iter() {
                    tracker.string("graph.runtime.sink.node_key", key);
                    bound.node.record_memory(tracker);
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.nodes_busy"),
        }
        match self.prepared_metadata.try_borrow() {
            Ok(metadata) => {
                tracker.hash_map("graph.runtime.sink.prepared_metadata", &metadata);
                for (key, owner) in metadata.iter() {
                    tracker.string("graph.runtime.sink.metadata_key", key);
                    if tracker.enter_local(owner) {
                        tracker.inline_value("graph.runtime.sink.metadata_owner", owner.as_ref());
                        owner.record_memory(tracker);
                    }
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.prepared_metadata_busy"),
        }
        match self.consumed_output_refusals.try_borrow() {
            Ok(refusals) => {
                tracker.hash_map("graph.runtime.sink.consumed_output_refusals", &refusals);
                for (key, refusal) in refusals.iter() {
                    tracker.string("graph.runtime.sink.consumed_output_key", key);
                    tracker.string(
                        "graph.runtime.sink.consumed_output_channel",
                        &refusal.channel,
                    );
                    tracker.string(
                        "graph.runtime.sink.consumed_output_consumer",
                        &refusal.consumer,
                    );
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.consumed_output_refusals_busy"),
        }
        self.envelope_specs.record_memory(tracker);
        match self.prompt_variants.try_borrow() {
            Ok(variants) => {
                tracker.vector("graph.runtime.sink.variants", &variants);
                match shared {
                    WorkerSharedRoots::Claim => {
                        for variant in variants.iter() {
                            variant.record_memory(tracker);
                        }
                    }
                    WorkerSharedRoots::RootOwned => {
                        // Variant-owned state (fresh lowered catalog/arena,
                        // program map, cursor) is worker-local and counted;
                        // the shared root-owned backing (source arena, store,
                        // names, pin) is labelled inside the scoped variant
                        // walk, so nothing is counted twice or nowhere.
                        for variant in variants.iter() {
                            variant.record_worker_scope_memory(tracker);
                        }
                    }
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.variants_busy"),
        }
        match shared {
            WorkerSharedRoots::Claim => store_memory(&self.segments, tracker),
            WorkerSharedRoots::RootOwned => {
                tracker.unknown("graph.runtime.sink.store_root_owned");
            }
        }
        match self.terminal_nodes.try_borrow() {
            Ok(terminals) => strings("graph.runtime.sink.terminal_nodes", &terminals, tracker),
            Err(_) => tracker.unknown("graph.runtime.sink.terminal_nodes_busy"),
        }
        tracker.hash_map("graph.runtime.sink.branch_roster", &self.branch_roster);
        for (key, entry) in &self.branch_roster {
            tracker.string("graph.runtime.sink.branch_node", key);
            tracker.string("graph.runtime.sink.branch_session", &entry.session);
        }
        match self.branch_outcomes.try_borrow() {
            Ok(outcomes) => {
                tracker.hash_map("graph.runtime.sink.branch_outcomes", &outcomes);
                for key in outcomes.keys() {
                    tracker.string("graph.runtime.sink.outcome_key", key);
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.branch_outcomes_busy"),
        }
        for (name, set) in [
            (
                "graph.runtime.sink.branch_activated_nodes",
                &self.branch_activated_nodes,
            ),
            (
                "graph.runtime.sink.branch_dispatched_nodes",
                &self.branch_dispatched_nodes,
            ),
            ("graph.runtime.sink.suspended_joins", &self.suspended_joins),
        ] {
            match set.try_borrow() {
                Ok(values) => strings(name, &values, tracker),
                Err(_) => tracker.unknown(name),
            }
        }
        if tracker.enter_local(&self.replay_calls) {
            tracker.inline_value("graph.runtime.sink.calls_owner", self.replay_calls.as_ref());
            match self.replay_calls.try_borrow() {
                Ok(calls) => {
                    tracker.vector("graph.runtime.sink.calls", &calls);
                    for call in calls.iter() {
                        tracker.string("graph.runtime.sink.call_trace", &call.trace_id);
                    }
                }
                Err(_) => tracker.unknown("graph.runtime.sink.calls_busy"),
            }
        }
        if tracker.enter_local(&self.replay_tools) {
            tracker.inline_value("graph.runtime.sink.tools_owner", self.replay_tools.as_ref());
            match self.replay_tools.try_borrow() {
                Ok(tools) => {
                    tracker.vector("graph.runtime.sink.tools", &tools);
                    for tool in tools.iter() {
                        tracker.string("graph.runtime.sink.tool_backend", &tool.backend);
                    }
                }
                Err(_) => tracker.unknown("graph.runtime.sink.tools_busy"),
            }
        }
        allowlist_memory(&self.context_overflow_substrings, tracker);
        match self.prefix_cache_blocks.try_borrow() {
            Ok(blocks) => blocks.record_memory(tracker),
            Err(_) => tracker.unknown("graph.runtime.sink.prefix_cache_blocks_busy"),
        }
        match self.playback_capture.try_borrow() {
            Ok(capture) => {
                if capture.is_some() {
                    tracker.unknown("graph.runtime.sink.playback_capture");
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.playback_capture_busy"),
        }
        match self.tool_dispatcher.try_borrow() {
            Ok(dispatcher) => {
                if dispatcher.is_some() {
                    tracker.unknown("graph.runtime.sink.tool_dispatcher");
                }
            }
            Err(_) => tracker.unknown("graph.runtime.sink.tool_dispatcher_busy"),
        }
        tracker.unknown("graph.runtime.sink.clock");
        tracker.unknown("graph.runtime.sink.endpoint_runtime");
        tracker.unknown("graph.runtime.sink.metrics_observer");
        tracker.unknown("graph.runtime.sink.request_observer");
        tracker.unknown("graph.runtime.sink.events");
    }
}

fn allowlist_memory(values: &Arc<[String]>, tracker: &mut MemoryTracker) {
    if tracker.enter_shared(values) {
        tracker.boxed("graph.runtime.context_overflow", values);
        for value in values.iter() {
            tracker.string("graph.runtime.context_overflow.string", value);
        }
    }
}

impl GraphWorkerBackend {
    /// Worker-scope retained census, invoked on this worker's own reactor via
    /// the placement control channel. Identical walk to the standalone
    /// visitor except that shared, root-owned structures — the segment store
    /// and the store-descending materializer/catalog state — are labelled
    /// rather than walked, so the root census remains their sole accountant.
    pub fn record_worker_scope_memory(&self, tracker: &mut MemoryTracker) {
        self.record_worker_memory(tracker, WorkerSharedRoots::RootOwned);
    }

    fn record_worker_memory(&self, tracker: &mut MemoryTracker, shared: WorkerSharedRoots) {
        request_identity::record_scope_memory(&self.request_identity_scope, tracker);
        tracker.string("graph.runtime.worker.model", &self.model);
        match shared {
            WorkerSharedRoots::Claim => store_memory(&self.segments, tracker),
            WorkerSharedRoots::RootOwned => {
                tracker.unknown("graph.runtime.worker.shared_store_root_scope");
            }
        }
        if tracker.enter_local(&self.materializer) {
            tracker.inline_value(
                "graph.runtime.worker.materializer_owner",
                self.materializer.as_ref(),
            );
            match shared {
                WorkerSharedRoots::Claim => self.materializer.record_memory(tracker),
                WorkerSharedRoots::RootOwned => {
                    self.materializer.record_worker_scope_memory(tracker);
                }
            }
        }
        allowlist_memory(&self.context_overflow_substrings, tracker);
        match self.active.try_borrow() {
            Ok(active) => {
                tracker.hash_map("graph.runtime.worker.active", &active);
                for trace in active.values() {
                    match trace {
                        ActiveGraphTrace::Graph { backend, sink } => {
                            if tracker.enter_local(backend) {
                                tracker.inline_value(
                                    "graph.runtime.worker.execution_owner",
                                    backend.as_ref(),
                                );
                                // Disambiguate from `TracePlacement::record_memory`:
                                // this walk is the retained-structure visitor.
                                MemoryFootprintSource::record_memory(backend.as_ref(), tracker);
                            }
                            if tracker.enter_local(sink) {
                                tracker
                                    .inline_value("graph.runtime.worker.sink_owner", sink.as_ref());
                                match shared {
                                    WorkerSharedRoots::Claim => sink.record_memory(tracker),
                                    WorkerSharedRoots::RootOwned => {
                                        sink.record_worker_scope_memory(tracker);
                                    }
                                }
                            }
                        }
                        ActiveGraphTrace::Driver { .. } => {
                            tracker.unknown("graph.runtime.worker.driver_future")
                        }
                    }
                }
            }
            Err(_) => tracker.unknown("graph.runtime.worker.active_busy"),
        }
        match self.pending_reports.try_borrow() {
            Ok(reports) => {
                tracker.hash_map("graph.runtime.worker.pending_reports", &reports);
                for (trace_id, pending) in reports.iter() {
                    tracker.string("graph.runtime.worker.reporting_trace_id", trace_id);
                    if tracker.enter_local(&pending.sink) {
                        tracker.inline_value(
                            "graph.runtime.worker.reporting_sink_owner",
                            pending.sink.as_ref(),
                        );
                        match shared {
                            WorkerSharedRoots::Claim => pending.sink.record_memory(tracker),
                            WorkerSharedRoots::RootOwned => {
                                pending.sink.record_worker_scope_memory(tracker)
                            }
                        }
                    }
                    // Driver/evidence finalization may have moved into the
                    // native owner future. Its sink remains walkable here.
                    tracker.unknown("graph.runtime.worker.report_finalization_future");
                }
            }
            Err(_) => tracker.unknown("graph.runtime.worker.pending_reports_busy"),
        }
        if let Some(path) = &self.playback_output {
            tracker.table(
                "graph.runtime.worker.playback_path",
                path.as_os_str().len(),
                path.capacity(),
                1,
            );
        }
        if self.replay_run_identity.is_some() {
            tracker.unknown("graph.runtime.worker.replay_run_identity");
        }
        if self.cache_bust.is_some() {
            tracker.unknown("graph.runtime.worker.cache_bust");
        }
        for name in [
            "clock",
            "endpoint_runtime",
            "metrics_observer",
            "request_observer",
            "events",
            "trace_driver",
        ] {
            tracker.unknown(&format!("graph.runtime.worker.{name}"));
        }
        if self.node_policy.is_some() {
            tracker.unknown("graph.runtime.worker.node_policy");
        }
        if self.phase_replay_timers.is_some() {
            tracker.unknown("graph.runtime.worker.phase_replay_timers");
        }
        if self.prefill_slots.is_some() {
            tracker.unknown("graph.runtime.worker.prefill_slots");
        }
    }
}

impl MemoryFootprintSource for GraphWorkerBackend {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.record_worker_memory(tracker, WorkerSharedRoots::Claim);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::graph::model::GraphRecord;

    struct UnusedEndpointRuntime;

    impl GraphEndpointRuntime for UnusedEndpointRuntime {
        fn materialize(&self, input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
            let _ = input;
            panic!("a census test sink never dispatches")
        }

        fn transport_label(&self) -> &'static str {
            "unused"
        }
    }

    fn sink_with_prepared_variant() -> EngineGraphSink {
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let (sender, _receiver) = mpsc::unbounded_channel();
        let observer = Rc::new(NativeMetricsObserver::new(
            clock.clone(),
            123,
            MetricsConfig::default(),
        ));
        let sink = EngineGraphSink {
            request_ids: request_identity::NodeRequestIdentities::new(
                request_identity::worker_scope(0, 0, 0),
            ),
            owner: RefCell::new(std::rc::Weak::new()),
            reports: report_tasks::GraphTraceReports::default(),
            idle_observer: None,
            clock,
            endpoint_runtime: Rc::new(UnusedEndpointRuntime),
            trace_id: "trace-variant-scope".into(),
            request_identity: None,
            nodes: RefCell::new(HashMap::new()),
            reply_tokens: RefCell::new(HashMap::new()),
            prepared_metadata: RefCell::new(HashMap::new()),
            consumed_output_refusals: RefCell::new(HashMap::new()),
            envelope_specs: program_envelopes::EnvelopeSpecs::default(),
            prompt_variants: RefCell::new(Vec::new()),
            segments: Arc::new(LayeredSegmentStore::default()),
            observer: observer.clone(),
            request_observer: observer,
            phase: Phase::Profiling,
            worker_id: 7,
            session_num: 0,
            report_session_num: 0,
            model: "test-model".into(),
            default_max_tokens: 1,
            // This census sink is never the public authored route and never
            // dispatches, so the dataset fallback is not bound into a body.
            bind_default_output_tokens: false,
            system_message: None,
            run_origin_ns: 123,
            raw_enabled: false,
            terminal_nodes: RefCell::new(HashSet::new()),
            failed_nodes: RefCell::new(HashSet::new()),
            branch_roster: HashMap::new(),
            branch_outcomes: RefCell::new(HashMap::new()),
            branch_activated_nodes: RefCell::new(HashSet::new()),
            branch_dispatched_nodes: RefCell::new(HashSet::new()),
            suspended_joins: RefCell::new(HashSet::new()),
            parents_suspended: Cell::new(0),
            parents_resumed: Cell::new(0),
            graphs_admitted: Cell::new(0),
            graphs_completed_to_end: Cell::new(0),
            events: Arc::new(ChannelRunnerGraphExecutionEventSink::new(sender)),
            cache_bust_marker: None,
            cache_bust_target: aiperf_workloads::input::graph_input::CacheBustTarget::None,
            cache_bust_media_uuids: false,
            arrivals: Cell::new(0),
            terminal_records: Cell::new(0),
            profiling_records: Cell::new(0),
            tool_dispatcher: RefCell::new(None),
            replay_calls: Rc::new(RefCell::new(Vec::new())),
            replay_tools: Rc::new(RefCell::new(Vec::new())),
            replay_warmup: RefCell::new(None),
            replay_warmup_ordinal: Cell::new(None),
            prefix_cache_blocks: RefCell::new(
                aiperf_workloads::agentx::metrics::TheoreticalPrefixCacheAccumulator::new(),
            ),
            playback_capture: RefCell::new(None),
            playback_capture_failure: Cell::new(None),
            selected_outputs: None,
            context_overflow_substrings: Arc::from(Vec::<String>::new()),
        };
        // Populate the variant directly rather than through admission policy,
        // so the census test does not couple to admission-time gating.
        let variant =
            GraphPromptVariant::prepare(&GraphRecord::default(), sink.segments.as_ref(), None)
                .expect("an empty graph prepares a variant");
        sink.prompt_variants.borrow_mut().push(variant);
        sink
    }

    /// Worker-scope census counts variant-owned state and labels the shared
    /// backing; the full walk still accounts the store.
    #[test]
    fn worker_scope_sink_walk_counts_variant_state_and_labels_shared_backing() {
        let sink = sink_with_prepared_variant();
        assert_eq!(sink.prompt_variants.borrow().len(), 1);

        let mut scoped = MemoryTracker::default();
        sink.record_worker_scope_memory(&mut scoped);
        let scoped = scoped.finish();
        // The variant-owned program map is counted in worker scope.
        assert!(
            scoped
                .components
                .iter()
                .any(|row| row.name == "graph.variant.program_map" && row.elements == 1),
            "variant-owned program map must be counted: {scoped:?}"
        );
        // The sink's shared store is labelled root-owned, never walked.
        assert!(
            scoped
                .untracked_owners
                .contains(&"graph.runtime.sink.store_root_owned".to_owned())
        );
        assert!(
            !scoped
                .components
                .iter()
                .any(|row| row.name == "graph.runtime.store_owner"),
            "worker scope must not re-claim the root-owned store"
        );

        let full = sink.memory_footprint();
        assert!(
            full.components
                .iter()
                .any(|row| row.name == "graph.runtime.store_owner"),
            "the claim walk still accounts the shared store"
        );
    }

    /// A join still awaiting its resumption is live per-trace sink state, so
    /// the worker census counts it beside the other branch-tally node sets.
    #[test]
    fn worker_scope_sink_walk_counts_suspended_joins() {
        let sink = sink_with_prepared_variant();
        sink.suspended_joins
            .borrow_mut()
            .insert("suspended-join-node".to_owned());

        let mut scoped = MemoryTracker::default();
        sink.record_worker_scope_memory(&mut scoped);
        let scoped = scoped.finish();
        assert!(
            scoped
                .components
                .iter()
                .any(|row| row.name == "graph.runtime.sink.suspended_joins"
                    && row.element_bytes == std::mem::size_of::<String>() as u64
                    && row.elements == 1),
            "the suspended join set must be counted as one table entry: {scoped:?}"
        );
    }
}
