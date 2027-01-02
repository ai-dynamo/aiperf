// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained dataset domain values; private resident caches are visited by their owner.

use std::borrow::Cow;

use crate::dataset::model::{
    AccuracyAssociation, ContentGroup, Conversation, ConversationBranch, ConversationMetadata,
    DagMetadata, Turn, TurnMetadata, TurnPrerequisite,
};
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;

impl MemoryFootprintSource for AccuracyAssociation {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.correlation_id.record_memory(tracker);
        // The task label is a shared handle, so its backing bytes are counted
        // once across every association that references the same allocation.
        if tracker.enter_shared(&self.task) {
            tracker.shared_bytes("dataset.accuracy.task", self.task.as_bytes());
        }
    }
}

impl MemoryFootprintSource for ContentGroup {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        // A borrowed name points into the binary's static data, so it adds no
        // resident heap; counting it once per group would invent bytes.
        if let Cow::Owned(name) = &self.name {
            tracker.string("dataset.content.name", name);
        }
        tracker.small_vector("dataset.content.handles", &self.handles);
        tracker.small_vector("dataset.content.uuids", &self.uuids);
        for uuid in &self.uuids {
            tracker.string("dataset.content.uuid", uuid);
        }
    }
}

impl MemoryFootprintSource for TurnPrerequisite {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if let Some(branch) = &self.branch_id {
            branch.record_memory(tracker);
        }
        tracker.small_vector(
            "dataset.prerequisite.children",
            &self.child_conversation_ids,
        );
        for id in &self.child_conversation_ids {
            id.record_memory(tracker);
        }
        for value in [&self.barrier_id, &self.event_name].into_iter().flatten() {
            tracker.string("dataset.prerequisite.labels", value);
        }
    }
}

impl MemoryFootprintSource for ConversationBranch {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.branch_id.record_memory(tracker);
        tracker.small_vector("dataset.branch.children", &self.child_conversation_ids);
        for id in &self.child_conversation_ids {
            id.record_memory(tracker);
        }
    }
}

impl MemoryFootprintSource for DagMetadata {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.small_vector("dataset.dag.branches", &self.branches);
        for branch in &self.branches {
            branch.record_memory(tracker);
        }
        if let Some(parent) = &self.parent_conversation_id {
            parent.record_memory(tracker);
        }
        self.root_conversation_id.record_memory(tracker);
    }
}

impl MemoryFootprintSource for Turn {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        if let Some(role) = &self.role {
            tracker.string("dataset.turn.role", role);
        }
        if let Some(model) = &self.model {
            model.record_memory(tracker);
        }
        for value in [&self.endpoint, &self.source_kind].into_iter().flatten() {
            tracker.string("dataset.turn.labels", value);
        }
        if let Some(source) = &self.replay_source {
            tracker.string("dataset.turn.source_trace_id", &source.trace_id);
            tracker.string("dataset.turn.source_kind", &source.kind);
        }
        tracker.small_vector("dataset.turn.content", &self.content);
        for group in &self.content {
            group.record_memory(tracker);
        }
        tracker.small_vector("dataset.turn.prerequisites", &self.prerequisites);
        for prerequisite in &self.prerequisites {
            prerequisite.record_memory(tracker);
        }
        tracker.small_vector("dataset.turn.branch_ids", &self.branch_ids);
        for branch in &self.branch_ids {
            branch.record_memory(tracker);
        }
        tracker.small_vector("dataset.turn.body_handles", &self.body);
    }
}

impl MemoryFootprintSource for TurnMetadata {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        tracker.small_vector("dataset.metadata.turn.branch_ids", &self.branch_ids);
        for branch in &self.branch_ids {
            branch.record_memory(tracker);
        }
        tracker.small_vector("dataset.metadata.turn.prerequisites", &self.prerequisites);
        for prerequisite in &self.prerequisites {
            prerequisite.record_memory(tracker);
        }
        if let Some(kind) = &self.source_kind {
            tracker.string("dataset.metadata.turn.source_kind", kind);
        }
        if let Some(source) = &self.replay_source {
            tracker.string("dataset.metadata.turn.source_trace_id", &source.trace_id);
            tracker.string("dataset.metadata.turn.reconstruction_kind", &source.kind);
        }
    }
}

impl MemoryFootprintSource for Conversation {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.session_id.record_memory(tracker);
        tracker.vector("dataset.conversation.turns", &self.turns);
        for turn in &self.turns {
            turn.record_memory(tracker);
        }
        if let Some(accuracy) = &self.accuracy {
            accuracy.record_memory(tracker);
        }
        if let Some(dag) = &self.dag {
            dag.record_memory(tracker);
        }
    }
}

impl MemoryFootprintSource for ConversationMetadata {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        self.conversation_id.record_memory(tracker);
        tracker.small_vector("dataset.metadata.conversation.turns", &self.turns);
        for turn in &self.turns {
            turn.record_memory(tracker);
        }
        if let Some(accuracy) = &self.accuracy {
            accuracy.record_memory(tracker);
        }
        if let Some(dag) = &self.dag {
            dag.record_memory(tracker);
        }
    }
}
