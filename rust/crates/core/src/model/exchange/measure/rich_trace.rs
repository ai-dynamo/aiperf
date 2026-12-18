// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained rich HTTP trace carried alongside the compact [`RequestTrace`].
//!
//! [`super::trace::TraceData`] captures every fact the oracle's
//! `AioHttpTraceData` capture holds, but the compact [`RequestTrace`] collapses
//! it to durations and counters for the metrics pipeline. When a run requests
//! `--export-http-trace`, the HTTP sink additionally retains the full capture —
//! plus the already-redacted request headers and the response headers — so the
//! records writer can project the oracle's `TraceDataExport` shape into
//! `records.jsonl`.
//!
//! Clock domain: timestamps are raw `Clock::now_ns()` at the producer seam and
//! are rebased to run-origin-relative nanoseconds by the metrics observer's
//! `record_response` alongside `start_ns`/`end_ns` (the observer owns the
//! raw→relative rebase for every response fact). The records writer then
//! projects relative→wall through its `OutputsWallClock`.
//!
//! Wire note: this struct rides `RecordIngest` (`crate::model::metrics`) as an
//! append-only optional field. Under the positional rmp_serde encoding new
//! fields may only ever be appended at the end of both this struct and
//! [`TraceData`] — a mid-struct insert shifts every later field.
//!
//! [`RequestTrace`]: super::request_trace::RequestTrace

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::trace::TraceData;

/// Full HTTP trace retained for the rich `trace_data` records projection.
///
/// Attached at the dispatch seam only when the run requests trace export;
/// `None` on the record otherwise and for every non-HTTP transport.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RichTraceData {
    /// Complete transport capture (phase timestamps, chunk vectors, counters,
    /// socket facts). See [`TraceData`] for the field contract.
    pub trace: TraceData,
    /// Request headers as sent, already redacted through
    /// [`crate::model::exchange::redact::redact_header_map`]. `None` when the turn's data policy
    /// forbids retaining request content (`restricted_transient`) — the fail-
    /// closed boundary means restricted turns export timings and counters only.
    #[serde(default)]
    pub request_headers: Option<BTreeMap<String, String>>,
    /// Response headers as received (lowercase names), redacted at the
    /// dispatch seam through the same shared matcher as the request headers —
    /// stricter than the oracle, which redacts only request headers at
    /// capture and exports response headers raw. `None`
    /// under the same policy boundary as `request_headers`.
    #[serde(default)]
    pub response_headers: Option<BTreeMap<String, String>>,
}

impl RichTraceData {
    /// Rebase every absolute timestamp from the raw clock domain to
    /// run-origin-relative nanoseconds. Durations derived later are differences
    /// and therefore invariant under this shift.
    pub fn rebase_origin(&mut self, origin_ns: i64) {
        self.trace.rebase_origin(origin_ns);
    }
}
