// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to the real controller presentation publisher.

use super::*;

/// The actual publisher, including its reliable-enqueue revision state.
pub struct Presentation(super::ControllerPresentation);

impl Presentation {
    /// Construct the production publisher with the authored wall-time anchor.
    pub fn new(anchor: Option<UtcMonotonicAnchor>) -> Self {
        Self(super::ControllerPresentation::new(anchor))
    }

    /// Project one controller tick through the real event writer.
    pub fn on_tick(
        &mut self,
        merger: &ControllerLiveMerger,
        events: &EventWriterHandle,
        sequencer: &Sequencer,
        now_ns: i64,
        stale_after_ns: i64,
    ) {
        self.0
            .on_tick(merger, events, sequencer, now_ns, stale_after_ns);
    }

    /// Observe whether a group census has actually entered reliable delivery.
    pub fn has_forwarded_memory(&self, worker_group_id: u32) -> bool {
        self.0.memory_revisions.contains_key(&worker_group_id)
    }
}
