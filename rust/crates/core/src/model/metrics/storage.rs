// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Storage-mode and ordinal-merge vocabulary shared by the metrics engine and
//! its configuration.

/// Selects how the metrics engine's column store retains per-record metric values.
///
/// Exact retention keeps every value for exact percentiles at the cost of memory
/// linear in the record count. Sketch retention streams each Record-metric value
/// into a bounded-memory t-digest (approximate percentiles; exact count/sum/min/max)
/// so memory stays O(1) in the record count — the opt-in high-request-rate mode.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum MetricsStorageMode {
    /// Retain every per-record value (exact percentiles, O(records) memory).
    #[default]
    Exact,
    /// Stream each value into a per-tag t-digest sketch (approximate percentiles,
    /// exact count/sum/min/max, O(1) memory).
    Sketch {
        /// t-digest compression (δ); larger keeps more centroids, finer quantiles.
        compression: f64,
    },
}

/// Conflict between exact stores addressed by absolute request ordinal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum OrdinalMergeError {
    /// At least one input uses approximate rather than exact storage.
    #[error("ordinal merging requires exact metric stores")]
    SketchStorage,
    /// A compact delta must map every dense source row exactly once.
    #[error("ordinal map does not match a dense exact metric delta")]
    InvalidMap,
    /// Both stores contain a record at the same absolute ordinal.
    #[error("request ordinal {ordinal} is occupied in both metric stores")]
    Overlap {
        /// The first conflicting absolute request ordinal.
        ordinal: usize,
    },
}
