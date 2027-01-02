// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publishes adaptive-scale measurement windows as reliable protocol-v2
//! `adaptive_window` events from wherever the adaptive controller runs: the
//! single-thread (`workers == 1`) engine path, or the distributed controller's
//! credit issuer, which decides for every worker group.

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::protocol::runner_v2::event::RunEventV2;
use {aiperf_workloads::adaptive::LiveWindows, aiperf_workloads::adaptive::control_variable_name};

use aiperf_workloads::adaptive::AdaptiveRunConfig;
use {crate::kernel::event_writer::EventWriterHandle, crate::kernel::event_writer::Sequencer};

/// The run's stdout event channel, shared by its adaptive phases.
#[derive(Clone)]
pub struct AdaptiveLivePublisher {
    events: EventWriterHandle,
    sequencer: Arc<Sequencer>,
    benchmark_id: String,
}

impl AdaptiveLivePublisher {
    /// Publish on the session's stdout channel (`events`, numbered by the
    /// session's one `sequencer`) for `benchmark_id`.
    #[must_use]
    pub fn new(
        events: EventWriterHandle,
        sequencer: Arc<Sequencer>,
        benchmark_id: impl Into<String>,
    ) -> Self {
        Self {
            events,
            sequencer,
            benchmark_id: benchmark_id.into(),
        }
    }

    /// A live-window subscription for one adaptive phase's `config`.
    #[must_use]
    pub fn windows(&self, config: &AdaptiveRunConfig) -> LiveWindows {
        let publisher = self.clone();
        LiveWindows {
            sink: Rc::new(move |mut window| {
                window.benchmark_id.clone_from(&publisher.benchmark_id);
                let event = |sequence| {
                    window.sequence = sequence;
                    RunEventV2::AdaptiveWindow(window)
                };
                if let Err(outcome) = publisher
                    .events
                    .enqueue_reliable_with(&publisher.sequencer, event)
                {
                    // The sequence number is spent: the parent sees a gap.
                    tracing::warn!(?outcome, "adaptive_window event was not queued");
                }
            }),
            control_variable: control_variable_name(config.control_variable),
            sla_filters: config.sla_filters.clone(),
        }
    }
}
