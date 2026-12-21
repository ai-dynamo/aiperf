// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained graph plans, topology indexes, metadata and shared snapshots.

use std::collections::BTreeMap;

use crate::host_probe::memory_footprint::MemoryFootprintSource;
use crate::host_probe::memory_footprint::MemoryTracker;
use serde_json::Value;

use crate::model::graph::driver::{ReplayTraceMetadata, TraceEnvironmentSpec};
use crate::model::graph::input::GraphInputBundle;
use crate::model::graph::model::{
    Count, ExecutableGraphNode, GraphRecord, GraphTracePlan, GraphTraceProgram, LlmNode,
    ParsedGraph, TraceRecord,
};

pub(crate) fn json_map(name: &str, values: &BTreeMap<String, Value>, tracker: &mut MemoryTracker) {
    tracker.btree(name, values);
    for (key, value) in values {
        tracker.string(&format!("{name}.keys"), key);
        tracker.json(name, value);
    }
}

impl MemoryFootprintSource for LlmNode {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.string("graph.llm.output", &self.output);
        tracker.vector("graph.llm.inputs", &self.inputs);
        if let Some(messages) = &self.current_turn_messages {
            tracker.vector("graph.llm.current_turn_messages", messages);
        }
        for input in &self.inputs {
            tracker.string("graph.llm.inputs.channel", &input.channel);
            if let Count::Word(word) = &input.count {
                tracker.string("graph.llm.inputs.count", word);
            }
        }
        if let Some(model) = self
            .request
            .as_ref()
            .and_then(|request| request.model.as_ref())
        {
            tracker.string("graph.llm.request.model", model);
        }
        json_map("graph.llm.metadata", &self.metadata, tracker);
    }
}

impl MemoryFootprintSource for GraphRecord {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if tracker.enter_shared(&self.programs) {
            tracker.inline_value("graph.programs.owner", self.programs.as_ref());
            self.programs.record_memory(tracker);
        }
        if tracker.enter_shared(&self.program_channels) {
            tracker.inline_value(
                "graph.program_channels.owner",
                self.program_channels.as_ref(),
            );
            tracker.vector("graph.program_channels.names", &self.program_channels);
            for name in self.program_channels.iter() {
                tracker.string("graph.program_channels.name", name);
            }
        }
        for value in [&self.version, &self.system].into_iter().flatten() {
            tracker.string("graph.header", value);
        }
        // The channel-spec map is a shared handle: every trace lowered from one
        // authored document points at one map, so count its bytes once.
        if tracker.enter_shared(&self.state) {
            tracker.inline_value("graph.channels.owner", self.state.as_ref());
            tracker.btree("graph.channels", &self.state);
            for key in self.state.keys() {
                tracker.string("graph.channels.keys", key);
            }
        }
        // The node map is a shared handle: traces that lower to the same
        // topology point at one map, so count its bytes once.
        if tracker.enter_shared(&self.nodes) {
            tracker.inline_value("graph.nodes.owner", self.nodes.as_ref());
            tracker.btree("graph.nodes", &self.nodes);
            for (key, node) in self.nodes.iter() {
                tracker.string("graph.nodes.keys", key);
                match node {
                    ExecutableGraphNode::Llm(node) => node.record_memory(tracker),
                    ExecutableGraphNode::NoRequest(node) => {
                        tracker.string("graph.no_request.output", &node.output);
                        tracker.vector("graph.no_request.inputs", &node.inputs);
                        for input in &node.inputs {
                            tracker.string("graph.no_request.input.channel", &input.channel);
                        }
                        json_map("graph.no_request.metadata", &node.metadata, tracker);
                    }
                    ExecutableGraphNode::Tool(node) => {
                        tracker.string("graph.tool.output", &node.output);
                        tracker.vector("graph.tool.commands", &node.commands);
                        tracker.vector("graph.tool.call_ids", &node.tool_call_ids);
                        tracker.vector("graph.tool.dispositions", &node.dispositions);
                        for command in &node.commands {
                            tracker.string("graph.tool.command.bytes", command);
                        }
                        for id in &node.tool_call_ids {
                            tracker.string("graph.tool.call_id.bytes", id);
                        }
                        for disposition in &node.dispositions {
                            if let Some(hash) = &disposition.output_blake3 {
                                tracker.string("graph.tool.disposition.output_blake3", hash);
                            }
                        }
                    }
                }
            }
        }
        tracker.vector("graph.edges", &self.edges);
        for edge in &self.edges {
            tracker.string("graph.edges.source", &edge.source);
            tracker.string("graph.edges.target", &edge.target);
        }
    }
}

impl MemoryFootprintSource for TraceRecord {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.string("graph.trace.id", &self.id);
        if let Some(reference) = &self.graph_ref {
            tracker.string("graph.trace.graph_ref", reference);
        }
        json_map("graph.trace.initial_state", &self.initial_state, tracker);
    }
}

impl MemoryFootprintSource for GraphTracePlan {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.graph.record_memory(tracker);
        self.trace.record_memory(tracker);
    }
}

impl MemoryFootprintSource for TraceEnvironmentSpec {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.string("graph.environment.kind", &self.kind);
        json_map("graph.environment.data", &self.data, tracker);
    }
}

impl MemoryFootprintSource for ReplayTraceMetadata {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        for value in [
            &self.identity.adapter,
            &self.identity.family,
            &self.identity.task_id,
            &self.source_digest,
            &self.request_profile_identity,
        ] {
            tracker.string("graph.replay.identity", value);
        }
        for value in [
            &self.identity.primary_role,
            &self.normalization_target_digest,
        ]
        .into_iter()
        .flatten()
        {
            tracker.string("graph.replay.optional_identity", value);
        }
        tracker.vector(
            "graph.replay.target_output_tokens",
            &self.target_output_tokens,
        );
        json_map(
            "graph.replay.annotations",
            &self.comparability_annotations,
            tracker,
        );
    }
}

impl MemoryFootprintSource for GraphTraceProgram {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.profiling.record_memory(tracker);
        if let Some(warmup) = &self.warmup {
            warmup.record_memory(tracker);
        }
        if let Some(environment) = &self.environment {
            environment.record_memory(tracker);
        }
        if let Some(replay) = &self.replay {
            replay.record_memory(tracker);
        }
        self.driver.record_memory(tracker);
    }
}

impl MemoryFootprintSource for GraphInputBundle {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.vector("graph.bundle.programs", &self.programs);
        for program in &self.programs {
            program.record_memory(tracker);
        }
        record_store(&self.segments, tracker);
        tracker.string("graph.bundle.metadata.format", &self.metadata.format);
        tracker.vector(
            "graph.bundle.metadata.warnings",
            &self.metadata.warning_facts,
        );
        for warning in &self.metadata.warning_facts {
            tracker.string("graph.bundle.warning.code", &warning.code);
            tracker.btree("graph.bundle.warning.context", &warning.context);
            for (key, value) in &warning.context {
                tracker.string("graph.bundle.warning.context.key", key);
                tracker.string("graph.bundle.warning.context.value", value);
            }
        }
        if let Some(windows) = &self.concurrent_windows {
            tracker.vector("graph.bundle.windows", windows);
            for window in windows {
                record_store(&window.segments, tracker);
                window.partial_graph.record_memory(tracker);
            }
        }
    }
}

fn record_store(
    store: &std::sync::Arc<dyn crate::segment_store::segment::SegmentStore>,
    tracker: &mut MemoryTracker,
) {
    if tracker.enter_shared(store) {
        tracker.inline_value("graph.bundle.store_owner", store.as_ref());
        store.record_store_memory(tracker);
    }
}

impl MemoryFootprintSource for ParsedGraph {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.graph.record_memory(tracker);
        tracker.btree("graph.parsed.graphs", &self.graphs);
        for (key, graph) in &self.graphs {
            tracker.string("graph.parsed.graphs.keys", key);
            graph.record_memory(tracker);
        }
        tracker.vector("graph.parsed.traces", &self.traces);
        for trace in &self.traces {
            trace.record_memory(tracker);
        }
    }
}
