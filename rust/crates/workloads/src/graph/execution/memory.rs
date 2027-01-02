// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Live trace contexts reachable through the local execution registry.

use super::*;
use aiperf_core::host_probe::memory_footprint::MemoryFootprintSource;
use aiperf_core::host_probe::memory_footprint::MemoryTracker;

impl<M: WireMessage> MemoryFootprintSource for LocalGraphTraceExecutionBackend<M> {
    fn record_memory(&self, tracker: &mut MemoryTracker) {
        let active = self.active.borrow();
        tracker.vector("graph.execution.active_contexts", &active);
        for context in active.iter().filter_map(Weak::upgrade) {
            if tracker.enter_local(&context) {
                tracker.inline_value("graph.execution.context_owner", context.as_ref());
                context.record_memory(tracker);
            }
        }
        let aborts = self.flat_aborts.borrow();
        tracker.vector("graph.execution.flat_aborts", &aborts);
        for abort in aborts.iter().filter_map(Weak::upgrade) {
            if tracker.enter_local(&abort) {
                tracker.inline_value("graph.execution.flat_abort_owner", abort.as_ref());
                abort.record_memory(tracker);
            }
        }
        for name in [
            "clock",
            "materializer_trait",
            "sink_trait",
            "node_policy",
            "node_failure",
        ] {
            tracker.unknown(&format!("graph.execution.{name}"));
        }
        if self.catalog.is_some() {
            tracker.unknown("graph.execution.source_catalog");
        }
        if self.phase_replay_timers.is_some() {
            tracker.unknown("graph.execution.phase_replay_timers");
        }
        // Executor futures own their scheduling stack outside the backend registry.
        tracker.unknown("graph.execution.inflight_future_state");
    }
}
