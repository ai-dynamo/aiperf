// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Fine-grained connection and request trace timing.
//!
//! All timestamps use `Clock::now_ns()`. Per-chunk vectors are opt-in.

use serde::{Deserialize, Serialize};

/// Per-request trace timing. All `_ns` fields are clock-nanoseconds.
///
/// Serde is positional under rmp_serde (this struct rides `RecordIngest` inside
/// `RichTraceData` on the distributed shard wire): new fields only ever go at
/// the END — a mid-struct insert shifts every later field.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TraceData {
    pub connection_pool_wait_start_ns: Option<i64>,
    pub connection_pool_wait_end_ns: Option<i64>,
    pub tcp_connect_start_ns: Option<i64>,
    pub tcp_connect_end_ns: Option<i64>,
    pub tls_connect_start_ns: Option<i64>,
    pub tls_connect_end_ns: Option<i64>,
    pub connection_reused_ns: Option<i64>,
    pub dns_cache_hit_ns: Option<i64>,
    pub dns_cache_miss_ns: Option<i64>,
    pub dns_lookup_start_ns: Option<i64>,
    pub dns_lookup_end_ns: Option<i64>,
    pub request_send_start_ns: Option<i64>,
    pub request_headers_sent_ns: Option<i64>,
    pub request_send_end_ns: Option<i64>,
    pub request_chunks_count: u32,
    pub request_bytes_total: u64,
    pub request_chunks: Vec<(i64, u64)>,
    pub response_status_code: Option<u16>,
    pub response_reason: Option<String>,
    pub response_receive_start_ns: Option<i64>,
    pub response_headers_received_ns: Option<i64>,
    pub response_chunks_count: u32,
    pub response_bytes_total: u64,
    pub response_chunks: Vec<(i64, u64)>,
    pub response_receive_end_ns: Option<i64>,
    pub error_timestamp_ns: Option<i64>,
    pub local_ip: Option<String>,
    pub local_port: Option<u16>,
    pub remote_ip: Option<String>,
    pub remote_port: Option<u16>,
    /// Exact successful client HTTP response-body EOF.
    ///
    /// Captured only after the response reader has consumed the body to
    /// end-of-stream without error, so it is strictly the body boundary and
    /// never the last raw event. Distinct from
    /// [`response_receive_end_ns`](Self::response_receive_end_ns), which is the
    /// last raw chunk (a trailing usage-only frame or `[DONE]` can precede EOF
    /// by an arbitrary server delay), and from `RequestRecord::end_ns`, the
    /// transport terminal stamped after dispatch returns. This is the same
    /// worker clock domain as [`request_send_start_ns`](Self::request_send_start_ns).
    ///
    /// Appended last because serde is positional under `rmp_serde` (this struct
    /// rides `RecordIngest` inside `RichTraceData` on the distributed wire).
    #[serde(default)]
    pub response_body_eof_ns: Option<i64>,
}

pub fn diff(a: Option<i64>, b: Option<i64>) -> Option<i64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(y - x),
        _ => None,
    }
}

impl TraceData {
    /// Request send time (k6 http_req_sending).
    pub fn sending(&self) -> Option<i64> {
        diff(self.request_send_start_ns, self.request_send_end_ns)
    }
    /// TTFB / server processing (k6 http_req_waiting): send-complete to first
    /// response body byte (first SSE token for a streaming response).
    pub fn waiting(&self) -> Option<i64> {
        diff(self.request_send_end_ns, self.response_receive_start_ns)
    }
    /// Time to first response header: send-complete to response headers
    /// received. For a streaming LLM this is the server admit + prefill up to
    /// the response head, before the first token arrives (see [`waiting`]).
    ///
    /// [`waiting`]: Self::waiting
    pub fn time_to_first_header(&self) -> Option<i64> {
        diff(self.request_send_end_ns, self.response_headers_received_ns)
    }
    /// Response transfer time (k6 http_req_receiving).
    pub fn receiving(&self) -> Option<i64> {
        match self.response_chunks_count {
            0 => None,
            1 => Some(0),
            _ => diff(self.response_receive_start_ns, self.response_receive_end_ns),
        }
    }
    /// Total request duration (k6 http_req_duration).
    pub fn duration(&self) -> Option<i64> {
        diff(self.request_send_start_ns, self.response_receive_end_ns)
    }
    /// Connection pool wait (k6 http_req_blocked).
    ///
    /// No queue-entry event means the request did not wait, including on a
    /// fresh connection. An entered queue without an exit remains unmeasured.
    pub fn blocked(&self) -> Option<i64> {
        match self.connection_pool_wait_start_ns {
            None => Some(0),
            Some(_) => self.blocked_for_export(),
        }
    }
    /// Recorded pool-wait duration for rich trace export.
    ///
    /// Unlike the metric projection, a rich trace artifact omits the duration
    /// when either queue timestamp is absent, including a request that never queued.
    /// Metric-side CSV/Parquet trace columns, compact record traces, and live
    /// OTLP retain the no-wait zero instead of using this rich-only projection.
    pub fn blocked_for_export(&self) -> Option<i64> {
        diff(
            self.connection_pool_wait_start_ns,
            self.connection_pool_wait_end_ns,
        )
    }
    /// DNS lookup metric time (k6 http_req_looking_up).
    ///
    /// Cached, reused, and never-started lookups contribute zero to metric
    /// populations. Started but unfinished or reversed lookups remain absent.
    /// Rich trace exports deliberately retain the raw timestamp difference via
    /// [`Self::dns_lookup_for_export`] instead.
    pub fn dns_lookup(&self) -> Option<i64> {
        if self.dns_cache_hit_ns.is_some()
            || self.connection_reused_ns.is_some()
            || self.dns_lookup_start_ns.is_none()
        {
            Some(0)
        } else {
            self.dns_lookup_for_export()
                .filter(|duration| *duration >= 0)
        }
    }
    /// Recorded DNS duration for rich trace export, absent without both stamps.
    ///
    /// This raw projection must not zero-fill skipped lookups like the metric.
    pub fn dns_lookup_for_export(&self) -> Option<i64> {
        diff(self.dns_lookup_start_ns, self.dns_lookup_end_ns)
    }
    /// Pure TCP connect time.
    pub fn tcp_connect(&self) -> Option<i64> {
        diff(self.tcp_connect_start_ns, self.tcp_connect_end_ns)
    }
    /// TLS handshake time (`None` for cleartext).
    pub fn tls_handshake(&self) -> Option<i64> {
        diff(self.tls_connect_start_ns, self.tls_connect_end_ns)
    }
    /// Total connect time TCP+TLS (k6 http_req_connecting): from the TCP connect
    /// start to the end of TLS (or of TCP when cleartext).
    pub fn connecting(&self) -> Option<i64> {
        let end = self.tls_connect_end_ns.or(self.tcp_connect_end_ns);
        diff(self.tcp_connect_start_ns, end)
    }

    /// Rebase every absolute timestamp by subtracting `origin_ns`, moving the
    /// capture from the raw clock domain to run-origin-relative nanoseconds.
    /// Durations derived from the rebased values are differences and therefore
    /// invariant under the shift. Subtraction saturates, matching the metrics
    /// observer's `relative_absolute_ns` discipline.
    pub fn rebase_origin(&mut self, origin_ns: i64) {
        for timestamp in self.timestamps_mut() {
            *timestamp = timestamp.saturating_sub(origin_ns);
        }
    }

    /// Translates absolute timestamps without changing durations or byte counts.
    /// Returns `None` on overflow without changing the trace.
    pub fn shift_timeline(&mut self, delta_ns: i64) -> Option<()> {
        for timestamp in self.timestamps_mut() {
            timestamp.checked_add(delta_ns)?;
        }
        for timestamp in self.timestamps_mut() {
            *timestamp += delta_ns;
        }
        Some(())
    }

    fn timestamps_mut(&mut self) -> impl Iterator<Item = &mut i64> {
        [
            &mut self.connection_pool_wait_start_ns,
            &mut self.connection_pool_wait_end_ns,
            &mut self.tcp_connect_start_ns,
            &mut self.tcp_connect_end_ns,
            &mut self.tls_connect_start_ns,
            &mut self.tls_connect_end_ns,
            &mut self.connection_reused_ns,
            &mut self.dns_cache_hit_ns,
            &mut self.dns_cache_miss_ns,
            &mut self.dns_lookup_start_ns,
            &mut self.dns_lookup_end_ns,
            &mut self.request_send_start_ns,
            &mut self.request_headers_sent_ns,
            &mut self.request_send_end_ns,
            &mut self.response_receive_start_ns,
            &mut self.response_headers_received_ns,
            &mut self.response_receive_end_ns,
            &mut self.response_body_eof_ns,
            &mut self.error_timestamp_ns,
        ]
        .into_iter()
        .flatten()
        .chain(
            self.request_chunks
                .iter_mut()
                .chain(&mut self.response_chunks)
                .map(|(timestamp, _)| timestamp),
        )
    }

    /// Convert to a wall-clock export using an explicit `(clock_ns, wall_ns)`
    /// reference pair. The crate never reads a wall clock itself.
    pub fn to_export(&self, reference: TraceReference) -> TraceExport {
        let conv = |v: Option<i64>| v.map(|p| reference.wall_ns + (p - reference.clock_ns));
        TraceExport {
            request_send_start_ns: conv(self.request_send_start_ns),
            request_chunks: self
                .request_chunks
                .iter()
                .map(|(timestamp_ns, size)| {
                    (
                        reference.wall_ns + (*timestamp_ns - reference.clock_ns),
                        *size,
                    )
                })
                .collect(),
            response_receive_start_ns: conv(self.response_receive_start_ns),
            response_receive_end_ns: conv(self.response_receive_end_ns),
            response_chunks: self
                .response_chunks
                .iter()
                .map(|(timestamp_ns, size)| {
                    (
                        reference.wall_ns + (*timestamp_ns - reference.clock_ns),
                        *size,
                    )
                })
                .collect(),
            dns_cache_hit_ns: conv(self.dns_cache_hit_ns),
            dns_cache_miss_ns: conv(self.dns_cache_miss_ns),
            sending_ns: self.sending(),
            waiting_ns: self.waiting(),
            receiving_ns: self.receiving(),
            duration_ns: self.duration(),
            blocked_ns: self.blocked_for_export(),
            dns_lookup_ns: self.dns_lookup_for_export(),
            connecting_ns: self.connecting(),
            response_status_code: self.response_status_code,
            local_port: self.local_port,
            remote_port: self.remote_port,
        }
    }
}

/// A `(clock_ns, wall_ns)` pairing captured by the caller for wall-clock export.
#[derive(Debug, Clone, Copy)]
pub struct TraceReference {
    pub clock_ns: i64,
    pub wall_ns: i64,
}

/// Wall-clock trace export (k6/HAR-compatible durations pre-computed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceExport {
    pub request_send_start_ns: Option<i64>,
    pub request_chunks: Vec<(i64, u64)>,
    pub response_receive_start_ns: Option<i64>,
    pub response_receive_end_ns: Option<i64>,
    pub response_chunks: Vec<(i64, u64)>,
    pub dns_cache_hit_ns: Option<i64>,
    pub dns_cache_miss_ns: Option<i64>,
    pub sending_ns: Option<i64>,
    pub waiting_ns: Option<i64>,
    pub receiving_ns: Option<i64>,
    pub duration_ns: Option<i64>,
    pub blocked_ns: Option<i64>,
    pub dns_lookup_ns: Option<i64>,
    pub connecting_ns: Option<i64>,
    pub response_status_code: Option<u16>,
    pub local_port: Option<u16>,
    pub remote_port: Option<u16>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn td() -> TraceData {
        TraceData {
            request_send_start_ns: Some(1_000),
            request_send_end_ns: Some(1_200),
            response_receive_start_ns: Some(1_500),
            response_receive_end_ns: Some(2_000),
            response_chunks_count: 3,
            connection_pool_wait_start_ns: Some(100),
            connection_pool_wait_end_ns: Some(150),
            dns_lookup_start_ns: Some(200),
            dns_lookup_end_ns: Some(260),
            dns_cache_miss_ns: Some(190),
            tcp_connect_start_ns: Some(300),
            tcp_connect_end_ns: Some(500),
            request_chunks: vec![(1_200, 12)],
            response_chunks: vec![(1_500, 4), (2_000, 8)],
            ..TraceData::default()
        }
    }

    #[test]
    fn durations_match_k6_har_math() {
        let t = td();
        assert_eq!(t.sending(), Some(200));
        assert_eq!(t.waiting(), Some(300));
        assert_eq!(t.receiving(), Some(500));
        assert_eq!(t.duration(), Some(1_000));
        assert_eq!(t.blocked(), Some(50));
        assert_eq!(t.dns_lookup(), Some(60));
        assert_eq!(t.connecting(), Some(200));
    }

    #[test]
    fn blocked_time_distinguishes_no_wait_from_an_unfinished_wait() {
        for (start, end, metric, exported) in [
            (None, None, Some(0), None),
            (Some(100), None, None, None),
            (Some(100), Some(150), Some(50), Some(50)),
        ] {
            let trace = TraceData {
                connection_pool_wait_start_ns: start,
                connection_pool_wait_end_ns: end,
                ..TraceData::default()
            };
            assert_eq!(trace.blocked(), metric);
            assert_eq!(trace.blocked_for_export(), exported);
            assert_eq!(
                trace
                    .to_export(TraceReference {
                        clock_ns: 0,
                        wall_ns: 0
                    })
                    .blocked_ns,
                exported
            );
        }
    }

    #[test]
    fn dns_lookup_metric_policy_preserves_raw_export_difference() {
        for (cached, reused, start, end, metric) in [
            (false, false, None, None, Some(0)),
            (true, false, None, None, Some(0)),
            (false, true, None, None, Some(0)),
            (true, false, Some(100), None, Some(0)),
            (false, true, Some(100), Some(90), Some(0)),
            (false, false, Some(100), None, None),
            (false, false, Some(100), Some(90), None),
            (false, false, Some(100), Some(100), Some(0)),
            (false, false, Some(100), Some(160), Some(60)),
        ] {
            let trace = TraceData {
                dns_cache_hit_ns: cached.then_some(10),
                connection_reused_ns: reused.then_some(20),
                dns_lookup_start_ns: start,
                dns_lookup_end_ns: end,
                ..TraceData::default()
            };
            assert_eq!(trace.dns_lookup(), metric, "{trace:?}");
            let raw_difference = diff(start, end);
            assert_eq!(trace.dns_lookup_for_export(), raw_difference);
            assert_eq!(
                trace
                    .to_export(TraceReference {
                        clock_ns: 0,
                        wall_ns: 0
                    })
                    .dns_lookup_ns,
                raw_difference
            );
        }
    }

    #[test]
    fn receiving_is_zero_for_single_chunk() {
        let mut t = td();
        t.response_chunks_count = 1;
        assert_eq!(t.receiving(), Some(0));
    }

    #[test]
    fn receiving_is_none_for_zero_chunks() {
        let mut t = td();
        t.response_chunks_count = 0;
        assert_eq!(t.receiving(), None);
    }

    #[test]
    fn export_converts_perf_to_wall() {
        let t = td();
        let exp = t.to_export(TraceReference {
            clock_ns: 1_000,
            wall_ns: 10_000,
        });
        assert_eq!(exp.request_send_start_ns, Some(10_000));
        assert_eq!(exp.response_receive_end_ns, Some(11_000));
        assert_eq!(exp.duration_ns, Some(1_000));
        assert_eq!(exp.dns_cache_miss_ns, Some(9_190));
        assert_eq!(exp.request_chunks, vec![(10_200, 12)]);
        assert_eq!(exp.response_chunks, vec![(10_500, 4), (11_000, 8)]);
    }

    #[test]
    fn rebase_origin_shifts_every_absolute_timestamp() {
        let mut t = td();
        t.error_timestamp_ns = Some(2_100);
        t.response_headers_received_ns = Some(1_400);
        t.response_body_eof_ns = Some(2_050);
        t.rebase_origin(1_000);
        assert_eq!(t.request_send_start_ns, Some(0));
        assert_eq!(t.request_send_end_ns, Some(200));
        assert_eq!(t.response_receive_start_ns, Some(500));
        assert_eq!(t.response_receive_end_ns, Some(1_000));
        assert_eq!(t.response_body_eof_ns, Some(1_050));
        assert_eq!(t.response_headers_received_ns, Some(400));
        assert_eq!(t.error_timestamp_ns, Some(1_100));
        assert_eq!(t.connection_pool_wait_start_ns, Some(-900));
        assert_eq!(t.dns_lookup_start_ns, Some(-800));
        assert_eq!(t.tcp_connect_end_ns, Some(-500));
        assert_eq!(t.request_chunks, vec![(200, 12)]);
        assert_eq!(t.response_chunks, vec![(500, 4), (1_000, 8)]);
        // Durations are differences: invariant under the shift.
        assert_eq!(t.duration(), Some(1_000));
        assert_eq!(t.sending(), Some(200));
        // Counters and absent fields are untouched.
        assert_eq!(t.response_chunks_count, 3);
        assert_eq!(t.tls_connect_start_ns, None);
    }
}
