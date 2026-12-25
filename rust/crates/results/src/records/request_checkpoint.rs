// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded per-request checkpoint production for a distributed controller.

use std::future::Future;
use std::pin::Pin;

use aiperf_core::model::metrics::accumulator::{MetricsConfig, RecordMetricValues};
use anyhow::Result;

use crate::records::writers::OutputsWallClock;
use aiperf_core::model::metrics::captured::CapturedRecord;

/// A worker-local sink that serializes canonical record rows and offers them to
/// bounded, acknowledged transport. A full queue explicitly degrades the live
/// checkpoint; the independent canonical final export remains complete.
pub trait RequestCheckpointSink: std::fmt::Debug + Send + Sync {
    /// Serialize and offer one completed record using the authoritative values
    /// already joined by the capture path. Implementations preserve the shared
    /// writer's skip-empty behavior and row bytes.
    fn write(
        &self,
        captured: &CapturedRecord,
        config: &MetricsConfig,
        values: Option<&RecordMetricValues>,
        include_trace: bool,
        wall_clock: &OutputsWallClock,
    ) -> Result<()>;

    /// Close the stream and verify its terminal receipt. Degraded streams never
    /// emit a valid closing receipt and their failure does not block final export.
    fn finish(&self) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>>;
}
