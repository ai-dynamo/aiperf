// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online aggregation of content-server transfers into media-fetch metrics.
//!
//! Each terminal [`ContentRequestRecord`] is joined to its originating request
//! via the `rid`/`mi`/`td` tag carried in the served query string, yielding a
//! per-fetch [`MediaRecord`] streamed to the artifact and folded into the
//! measured distributions (six on a real clock, five on a virtual clock).
//! Records that carry no parseable tag are counted and logged,
//! never silently dropped. The aggregator holds only compact numeric samples,
//! not the records themselves, so it scales with request volume.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

#[cfg(unix)]
use std::os::fd::{IntoRawFd, RawFd};
#[cfg(windows)]
use std::os::windows::io::{IntoRawHandle, RawHandle};

use serde::{Deserialize, Serialize};

use crate::content_server::model::ContentRequestRecord;
use aiperf_core::model::metrics::kernel::linear_distribution;
use aiperf_core::model::metrics::media_fetch::MediaFetchDistributions;
use aiperf_core::transport_sdk::media_tag::parse_media_tag;

/// Metric names.
pub const TIME_TO_MEDIA_FETCH: &str = "time_to_media_fetch";
pub const MEDIA_SERVING_LATENCY: &str = "media_serving_latency";
pub const MEDIA_TIME_TO_FIRST_BYTE: &str = "media_time_to_first_byte";
pub const MEDIA_TRANSFER_DURATION: &str = "media_transfer_duration";
pub const MEDIA_BYTES_SERVED: &str = "media_bytes_served";
pub const MEDIA_FETCH_COUNT: &str = "media_fetch_count";

/// One content-server fetch joined to the request/slot that carried it. Streamed
/// to the `media_records` artifact, one JSON object per line. Its derived total
/// order starts with `(rid, mi)` and then compares every remaining field in
/// declaration order, so duplicate keys cannot reintroduce arrival-order bytes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MediaRecord {
    /// Originating request id (`X-Request-ID`).
    pub rid: String,
    /// Zero-based media ordinal in the originating request payload's document
    /// walk order (a multi-turn payload's ordinals span all of its turns).
    pub mi: u32,
    /// Served path (`/content/...`).
    pub path: String,
    /// HTTP response status.
    pub status: u16,
    /// Body bytes the response yielded to the HTTP stack. This is the actual
    /// transferred count, which can be short of `expected_body_bytes` when the
    /// transfer was truncated.
    pub bytes: u64,
    /// Body length the response promised, when known. Absent when the response
    /// carried no `Content-Length` and no exact body size hint, and for HEAD,
    /// whose `Content-Length` describes the corresponding GET representation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_body_bytes: Option<u64>,
    /// Whether the transfer reached its terminal end. A `false` row is an
    /// aborted or truncated fetch: its `bytes` are partial and `error` names the
    /// terminal failure. Incomplete fetches never enter the completed-fetch
    /// distributions and are counted separately.
    pub completed: bool,
    /// Terminal transfer error when `completed` is `false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Dispatch to content-server arrival (clamped to 0 on clock skew).
    ///
    /// Absent on a virtual-clock run: the tag and the arrival stamp are both
    /// wall-clock reads, so on a timeline that has no wall clock the
    /// subtraction measures real IO latency against a virtual timeline. The
    /// field is omitted rather than carried as a number that cannot be
    /// compared with the rest of the run.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub time_to_media_fetch_ns: Option<i64>,
    /// Content-server arrival through terminal body.
    pub serving_latency_ns: u64,
    /// Arrival until response status/headers.
    pub time_to_first_byte_ns: u64,
    /// Arrival until first non-empty body chunk.
    pub time_to_first_body_byte_ns: u64,
    /// First through last non-empty body chunk.
    pub transfer_duration_ns: u64,
}

/// Finalized media-fetch metrics and drain accounting.
#[derive(Debug, Default)]
pub struct MediaMetricsSummary {
    /// Finalized distributions shared by local and distributed output: six on a
    /// real clock, or five with TTMF absent on a virtual clock.
    pub distributions: MediaFetchDistributions,
    /// Fetches successfully joined to a request, complete or not.
    pub total_fetches: u64,
    /// Joined fetches that reached their terminal end and feed the
    /// distributions.
    pub completed_fetches: u64,
    /// Joined fetches aborted or truncated before completion. Counted here and
    /// excluded from the completed-fetch distributions.
    pub incomplete_fetches: u64,
    /// Records excluded because they carried no parseable tag.
    pub unmatched: u64,
    /// Fetches whose negative `time_to_media_fetch` was clamped to 0.
    pub negative_ttmf: u64,
}

/// Per-request fetch rollup, keyed by `rid`.
#[derive(Debug, Default)]
struct RequestRollup {
    count: u32,
    bytes: u64,
}

/// Folds content-server records into media-fetch distributions online.
#[derive(Debug, Default)]
pub struct MediaFetchAggregator {
    /// Whether dispatch-to-arrival is measurable on this run's timeline. False
    /// for a virtual clock, whose timeline has no wall-clock pairing.
    measure_time_to_fetch: bool,
    time_to_fetch: Vec<f64>,
    serving_latency: Vec<f64>,
    time_to_first_byte: Vec<f64>,
    transfer_duration: Vec<f64>,
    per_request: HashMap<String, RequestRollup>,
    total_fetches: u64,
    completed_fetches: u64,
    incomplete_fetches: u64,
    unmatched: u64,
    negative_ttmf: u64,
}

impl MediaFetchAggregator {
    /// `measure_time_to_fetch` is `false` on a virtual-clock run, where the
    /// dispatch tag and the arrival stamp are wall-clock reads that cannot be
    /// placed on the run timeline.
    pub fn new(measure_time_to_fetch: bool) -> Self {
        Self {
            measure_time_to_fetch,
            ..Self::default()
        }
    }

    /// Ingest one served record. Returns the joined [`MediaRecord`] for the
    /// artifact, or `None` when the record carried no parseable tag.
    pub fn ingest(&mut self, record: &ContentRequestRecord) -> Option<MediaRecord> {
        let Some(tag) = parse_media_tag(&record.query_string) else {
            self.unmatched += 1;
            tracing::warn!(
                path = %record.path,
                query = %record.query_string,
                "content-server record has no media tag; excluded from media metrics"
            );
            return None;
        };
        self.total_fetches += 1;
        // A record with a terminal error is an aborted or truncated transfer.
        // Its timing samples measure the interruption, not a served fetch, so
        // they are counted separately and never folded into the completed
        // distributions.
        let completed = record.error.is_none();
        if completed {
            self.completed_fetches += 1;
        } else {
            self.incomplete_fetches += 1;
            tracing::debug!(
                rid = %tag.rid,
                mi = tag.mi,
                bytes = record.body_bytes,
                expected_bytes = ?record.expected_body_bytes,
                error = ?record.error,
                "incomplete media fetch counted separately from completed fetches"
            );
        }

        let time_to_media_fetch_ns = if self.measure_time_to_fetch {
            let raw_time_to_media_fetch_ns =
                i128::from(record.timestamp_ns) - i128::from(tag.dispatch_wall_ns);
            let sample = if raw_time_to_media_fetch_ns < 0 {
                self.negative_ttmf += 1;
                tracing::debug!(
                    rid = %tag.rid,
                    mi = tag.mi,
                    raw = %raw_time_to_media_fetch_ns,
                    "negative time_to_media_fetch clamped to 0 (clock skew)"
                );
                0
            } else {
                i64::try_from(raw_time_to_media_fetch_ns).unwrap_or(i64::MAX)
            };
            if completed {
                self.time_to_fetch.push(sample as f64);
            }
            Some(sample)
        } else {
            None
        };

        if completed {
            self.serving_latency.push(record.latency_ns as f64);
            self.time_to_first_byte
                .push(record.time_to_first_byte_ns as f64);
            self.transfer_duration
                .push(record.transfer_duration_ns as f64);
            // `time_to_first_body_byte_ns` is carried on the per-fetch artifact
            // for offline analysis but is not summarized into its own
            // distribution.
            //
            // Look the rollup up by reference first: every fetch after the
            // first for a request already has an entry, so cloning the rid into
            // an owned map key on every fetch is pure waste on the hot path.
            // Only a new rid allocates a key.
            if let Some(rollup) = self.per_request.get_mut(&tag.rid) {
                rollup.count += 1;
                rollup.bytes += record.body_bytes;
            } else {
                self.per_request
                    .entry(tag.rid.clone())
                    .or_insert(RequestRollup {
                        count: 1,
                        bytes: record.body_bytes,
                    });
            }
        }

        Some(MediaRecord {
            rid: tag.rid,
            mi: tag.mi,
            path: record.path.clone(),
            status: record.status_code,
            bytes: record.body_bytes,
            expected_body_bytes: record.expected_body_bytes,
            completed,
            error: record.error.clone(),
            time_to_media_fetch_ns,
            serving_latency_ns: record.latency_ns,
            time_to_first_byte_ns: record.time_to_first_byte_ns,
            time_to_first_body_byte_ns: record.time_to_first_body_byte_ns,
            transfer_duration_ns: record.transfer_duration_ns,
        })
    }

    /// Build the distributions from completed fetches only. Per-fetch metrics
    /// use one sample per completed fetch; `media_bytes_served` and
    /// `media_fetch_count` roll up to one sample per request. Incomplete fetches
    /// are accounted for in the returned counters, never as samples. Real-clock
    /// output has six distributions; virtual-clock output omits only TTMF.
    pub fn finish(self) -> MediaMetricsSummary {
        let per_request_bytes: Vec<f64> =
            self.per_request.values().map(|r| r.bytes as f64).collect();
        let per_request_count: Vec<f64> =
            self.per_request.values().map(|r| r.count as f64).collect();

        // Preserve the existing kernel, percentile band and sample stddev.
        let distribution = |tag, samples| linear_distribution(tag, samples, f64::NAN, 1);
        let distributions = MediaFetchDistributions {
            time_to_media_fetch: self
                .measure_time_to_fetch
                .then_some(self.time_to_fetch)
                .and_then(|samples| distribution(TIME_TO_MEDIA_FETCH, samples)),
            media_serving_latency: distribution(MEDIA_SERVING_LATENCY, self.serving_latency),
            media_time_to_first_byte: distribution(
                MEDIA_TIME_TO_FIRST_BYTE,
                self.time_to_first_byte,
            ),
            media_transfer_duration: distribution(MEDIA_TRANSFER_DURATION, self.transfer_duration),
            media_bytes_served: distribution(MEDIA_BYTES_SERVED, per_request_bytes),
            media_fetch_count: distribution(MEDIA_FETCH_COUNT, per_request_count),
        };

        MediaMetricsSummary {
            distributions,
            total_fetches: self.total_fetches,
            completed_fetches: self.completed_fetches,
            incomplete_fetches: self.incomplete_fetches,
            unmatched: self.unmatched,
            negative_ttmf: self.negative_ttmf,
        }
    }
}

#[cfg(unix)]
type PlatformHandle = RawFd;
#[cfg(windows)]
type PlatformHandle = RawHandle;

#[cfg(unix)]
fn platform_close(handle: PlatformHandle) -> io::Result<()> {
    // SAFETY: `close_file_with` transfers one owned descriptor to this call.
    // It is never retried after an error, so a reused descriptor cannot be
    // closed accidentally.
    let result = unsafe { libc::close(handle) };
    if result == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn platform_close(handle: PlatformHandle) -> io::Result<()> {
    // SAFETY: `close_file_with` transfers one owned handle to this call. It is
    // never retried after an error, and the consumed `File` cannot close it again.
    let result = unsafe { windows_sys::Win32::Foundation::CloseHandle(handle) };
    if result == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[cfg(unix)]
fn close_file_with(
    file: File,
    close: impl FnOnce(PlatformHandle) -> io::Result<()>,
) -> io::Result<()> {
    close(file.into_raw_fd())
}

#[cfg(windows)]
fn close_file_with(
    file: File,
    close: impl FnOnce(PlatformHandle) -> io::Result<()>,
) -> io::Result<()> {
    close(file.into_raw_handle())
}

/// JSONL writer for the `media_records` artifact: one [`MediaRecord`] per line.
///
/// The drain spools rows and hands them over in `(rid, mi)` order, so the
/// writer itself appends in whatever order it is given.
pub struct MediaRecordWriter {
    writer: BufWriter<File>,
    /// Reused serialization buffer. One record line is encoded here and then
    /// copied into the buffered file, so steady-state writes allocate nothing
    /// (the buffer keeps its capacity across records) and a serialization
    /// failure cannot leave a partial line in the artifact.
    line: Vec<u8>,
}

impl MediaRecordWriter {
    /// Create (or truncate) the artifact file, making parent directories as
    /// needed. The file exists even for a zero-fetch run.
    pub fn create(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        Ok(Self {
            writer: BufWriter::new(File::create(path)?),
            line: Vec::new(),
        })
    }

    /// Append one record as a single JSON line.
    pub fn write(&mut self, record: &MediaRecord) -> io::Result<()> {
        self.line.clear();
        serde_json::to_writer(&mut self.line, record).map_err(io::Error::other)?;
        self.writer.write_all(&self.line)?;
        self.writer.write_all(b"\n")
    }

    /// Flush buffered lines to the underlying file.
    #[cfg(any(test, feature = "test-util"))]
    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }

    /// Flush and sync the artifact, then close its file before returning.
    /// `BufWriter::into_inner` propagates buffered-flush failures, `sync_all`
    /// propagates filesystem errors, and the explicit platform close reports
    /// errors that a `File` destructor cannot observe.
    pub fn close(self) -> io::Result<()> {
        self.close_with(platform_close)
    }

    fn close_with(self, close: impl FnOnce(PlatformHandle) -> io::Result<()>) -> io::Result<()> {
        let file = self
            .writer
            .into_inner()
            .map_err(std::io::IntoInnerError::into_error)?;
        file.sync_all()?;
        // Converting into the raw handle transfers ownership to the closer.
        // There is no remaining `File` destructor and no close retry, so every
        // handle is closed at most once even when the platform close fails.
        close_file_with(file, close)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use aiperf_core::model::metrics::sidecar::SidecarStats;

    fn record(query: &str, arrival_ns: u64, latency_ns: u64, bytes: u64) -> ContentRequestRecord {
        ContentRequestRecord {
            timestamp_ns: arrival_ns,
            method: "GET".into(),
            path: "/content/images/x.png".into(),
            query_string: query.into(),
            http_version: "1.1".into(),
            client_host: String::new(),
            client_port: 0,
            request_headers: BTreeMap::new(),
            status_code: 200,
            content_type: "image/png".into(),
            response_headers: BTreeMap::new(),
            body_bytes: bytes,
            expected_body_bytes: Some(bytes),
            body_chunk_count: 1,
            latency_ns,
            time_to_first_byte_ns: latency_ns / 2,
            time_to_first_body_byte_ns: latency_ns / 2,
            transfer_duration_ns: latency_ns / 4,
            error: None,
        }
    }

    fn gauge(summary: &MediaMetricsSummary, name: &str) -> DistributionSnapshot {
        let metrics = summary.distributions.clone().into_metrics();
        let metric = metrics.get(name).expect("metric present");
        match &metric.series[0].stats {
            SidecarStats::Gauge(stats) => DistributionSnapshot {
                avg: stats.avg.as_f64().unwrap(),
                sum: stats.sum.as_f64().unwrap(),
                count: stats.count,
            },
            other => panic!("expected gauge, got {other:?}"),
        }
    }

    struct DistributionSnapshot {
        avg: f64,
        sum: f64,
        count: usize,
    }

    #[test]
    fn joins_records_and_rolls_up_per_request() {
        let mut agg = MediaFetchAggregator::new(true);
        // rid=A carries two media (mi 0,1); rid=B one.
        agg.ingest(&record("rid=A&mi=0&td=1000", 1300, 40, 100));
        agg.ingest(&record("rid=A&mi=1&td=1000", 1500, 60, 200));
        agg.ingest(&record("rid=B&mi=0&td=2000", 2400, 80, 500));
        // Missing tag -> excluded, counted.
        agg.ingest(&record("garbage=1", 9999, 10, 10));

        let summary = agg.finish();
        assert_eq!(summary.total_fetches, 3);
        assert_eq!(summary.unmatched, 1);

        // time_to_media_fetch per fetch: 300, 500, 400 -> avg 400, 3 samples.
        let ttmf = gauge(&summary, TIME_TO_MEDIA_FETCH);
        assert_eq!(ttmf.count, 3);
        assert!((ttmf.avg - 400.0).abs() < 1e-9);

        // serving latency per fetch: 40, 60, 80 -> sum 180.
        let serving = gauge(&summary, MEDIA_SERVING_LATENCY);
        assert!((serving.sum - 180.0).abs() < 1e-9);

        // bytes summed per request: A=300, B=500 -> 2 samples, sum 800.
        let bytes = gauge(&summary, MEDIA_BYTES_SERVED);
        assert_eq!(bytes.count, 2);
        assert!((bytes.sum - 800.0).abs() < 1e-9);

        // fetch count per request: A=2, B=1 -> 2 samples, avg 1.5.
        let fetches = gauge(&summary, MEDIA_FETCH_COUNT);
        assert_eq!(fetches.count, 2);
        assert!((fetches.avg - 1.5).abs() < 1e-9);
    }

    #[test]
    fn incomplete_fetch_is_marked_in_the_artifact_and_excluded_from_distributions() {
        use aiperf_core::model::metrics::report::MediaFetchCounters;

        let mut record = record("rid=A&mi=0&td=1000", 1300, 40, 400);
        record.expected_body_bytes = Some(1000);
        record.error = Some("response body dropped before completion".into());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("media_records.jsonl");
        let mut aggregator = MediaFetchAggregator::new(true);
        let media_record = aggregator.ingest(&record).unwrap();
        assert!(!media_record.completed);
        assert_eq!(
            media_record.error.as_deref(),
            Some("response body dropped before completion")
        );
        assert_eq!(media_record.bytes, 400);
        assert_eq!(media_record.expected_body_bytes, Some(1000));

        let mut writer = MediaRecordWriter::create(&path).unwrap();
        writer.write(&media_record).unwrap();
        writer.flush().unwrap();
        let row: serde_json::Value =
            serde_json::from_str(std::fs::read_to_string(&path).unwrap().trim()).unwrap();
        assert!(!row["completed"].as_bool().unwrap());
        assert_eq!(row["bytes"], 400);
        assert_eq!(row["expected_body_bytes"], 1000);
        assert_eq!(
            row["error"], "response body dropped before completion",
            "a truncated fetch must be identifiable in the persisted row"
        );

        let summary = aggregator.finish();
        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.completed_fetches, 0);
        assert_eq!(summary.incomplete_fetches, 1);
        assert!(
            summary.distributions.clone().into_metrics().is_empty(),
            "an incomplete fetch contributes no distribution sample"
        );
        summary
            .distributions
            .validate_counters(&MediaFetchCounters {
                total_fetches: summary.total_fetches,
                completed_fetches: summary.completed_fetches,
                incomplete_fetches: summary.incomplete_fetches,
                unmatched: summary.unmatched,
                negative_ttmf: summary.negative_ttmf,
            })
            .unwrap();
    }

    #[test]
    fn complete_fetches_are_counted_separately_from_incomplete_ones() {
        let mut aggregator = MediaFetchAggregator::new(true);
        let mut truncated = record("rid=A&mi=1&td=1000", 1500, 60, 200);
        truncated.expected_body_bytes = Some(500);
        truncated.error = Some("response body dropped before completion".into());
        aggregator.ingest(&record("rid=A&mi=0&td=1000", 1300, 40, 100));
        aggregator.ingest(&truncated);

        let summary = aggregator.finish();
        assert_eq!(summary.total_fetches, 2);
        assert_eq!(summary.completed_fetches, 1);
        assert_eq!(summary.incomplete_fetches, 1);
        let ttmf = gauge(&summary, TIME_TO_MEDIA_FETCH);
        assert_eq!(ttmf.count, 1, "only the completed fetch is sampled");
        // The per-request rollup also counts only the completed fetch.
        let fetches = gauge(&summary, MEDIA_FETCH_COUNT);
        assert_eq!(fetches.count, 1);
        assert_eq!(fetches.sum, 1.0);
    }

    #[test]
    fn finalized_media_preserves_all_six_statistics_and_local_projection() {
        use aiperf_core::model::metrics::report::MediaFetchCounters;
        use aiperf_core::model::report::units::Unit;
        let mut aggregator = MediaFetchAggregator::new(true);
        aggregator.ingest(&record("rid=A&mi=0&td=1000", 1300, 40, 100));
        aggregator.ingest(&record("rid=A&mi=1&td=1000", 1500, 60, 200));
        aggregator.ingest(&record("rid=B&mi=0&td=2000", 2400, 80, 500));
        aggregator.ingest(&record("untagged", 9999, 10, 10));
        let summary = aggregator.finish();
        summary
            .distributions
            .validate_counters(&MediaFetchCounters {
                total_fetches: summary.total_fetches,
                completed_fetches: summary.completed_fetches,
                incomplete_fetches: summary.incomplete_fetches,
                unmatched: summary.unmatched,
                negative_ttmf: summary.negative_ttmf,
            })
            .unwrap();
        let metrics = summary.distributions.into_metrics();
        let expected = [
            (
                TIME_TO_MEDIA_FETCH,
                Unit::Nanosecond,
                3,
                300.0,
                500.0,
                1200.0,
                100.0,
            ),
            (
                MEDIA_SERVING_LATENCY,
                Unit::Nanosecond,
                3,
                40.0,
                80.0,
                180.0,
                20.0,
            ),
            (
                MEDIA_TIME_TO_FIRST_BYTE,
                Unit::Nanosecond,
                3,
                20.0,
                40.0,
                90.0,
                10.0,
            ),
            (
                MEDIA_TRANSFER_DURATION,
                Unit::Nanosecond,
                3,
                10.0,
                20.0,
                45.0,
                5.0,
            ),
            (
                MEDIA_BYTES_SERVED,
                Unit::Byte,
                2,
                300.0,
                500.0,
                800.0,
                20000.0_f64.sqrt(),
            ),
            (
                MEDIA_FETCH_COUNT,
                Unit::Count,
                2,
                1.0,
                2.0,
                3.0,
                0.5_f64.sqrt(),
            ),
        ];
        assert_eq!(metrics.len(), expected.len());
        for (tag, unit, count, min, max, sum, std) in expected {
            let metric = &metrics[tag];
            assert_eq!(metric.unit, Some(unit));
            assert_eq!(metric.series.len(), 1);
            let series = &metric.series[0];
            assert!(
                series.labels.is_none()
                    && series.endpoint_url.is_none()
                    && series.timeslices.is_empty()
            );
            let SidecarStats::Gauge(stats) = &series.stats else {
                panic!("gauge")
            };
            assert_eq!(stats.tag, tag);
            assert_eq!(stats.count, count);
            let close = |actual: f64, expected: f64| {
                assert!(
                    (actual - expected).abs() < 1e-9,
                    "{tag}: {actual} != {expected}"
                )
            };
            close(stats.min.as_f64().unwrap(), min);
            close(stats.max.as_f64().unwrap(), max);
            close(stats.sum.as_f64().unwrap(), sum);
            close(stats.avg.as_f64().unwrap(), sum / count as f64);
            close(stats.std.unwrap(), std);
            assert_eq!(stats.percentiles.len(), 9);
            for percentile in [1, 5, 10, 25, 50, 75, 90, 95, 99] {
                close(
                    stats.percentiles[&percentile].as_f64().unwrap(),
                    min + (max - min) * f64::from(percentile) / 100.0,
                );
            }
        }
        let mut unmatched = MediaFetchAggregator::new(true);
        unmatched.ingest(&record("untagged", 999, 10, 20));
        let unmatched = unmatched.finish();
        assert_eq!(unmatched.unmatched, 1);
        assert_eq!(unmatched.distributions, MediaFetchDistributions::default());
    }

    #[test]
    fn negative_time_to_fetch_is_clamped_and_counted() {
        let mut agg = MediaFetchAggregator::new(true);
        // arrival before dispatch (clock skew).
        let rec = agg
            .ingest(&record("rid=A&mi=0&td=5000", 4000, 10, 10))
            .unwrap();
        assert_eq!(rec.time_to_media_fetch_ns, Some(0));
        let summary = agg.finish();
        assert_eq!(summary.negative_ttmf, 1);
    }

    #[test]
    fn u64_max_dispatch_is_counted_as_negative() {
        let mut agg = MediaFetchAggregator::new(true);
        let rec = agg
            .ingest(&record("rid=A&mi=0&td=18446744073709551615", 0, 10, 10))
            .unwrap();
        assert_eq!(rec.time_to_media_fetch_ns, Some(0));

        let summary = agg.finish();
        assert_eq!(summary.negative_ttmf, 1);
        let ttmf = gauge(&summary, TIME_TO_MEDIA_FETCH);
        assert_eq!(ttmf.count, 1);
        assert_eq!(ttmf.sum, 0.0);
    }

    #[test]
    fn dispatch_above_i64_max_does_not_overflow() {
        let mut agg = MediaFetchAggregator::new(true);
        let rec = agg
            .ingest(&record("rid=A&mi=0&td=9223372036854775808", 1, 10, 10))
            .unwrap();
        assert_eq!(rec.time_to_media_fetch_ns, Some(0));
        assert_eq!(agg.finish().negative_ttmf, 1);
    }

    #[test]
    fn large_positive_time_to_fetch_saturates_to_i64_max() {
        let mut agg = MediaFetchAggregator::new(true);
        let rec = agg
            .ingest(&record("rid=A&mi=0&td=0", u64::MAX, 10, 10))
            .unwrap();
        assert_eq!(rec.time_to_media_fetch_ns, Some(i64::MAX));

        let summary = agg.finish();
        assert_eq!(summary.negative_ttmf, 0);
        let ttmf = gauge(&summary, TIME_TO_MEDIA_FETCH);
        assert_eq!(ttmf.count, 1);
        assert_eq!(ttmf.sum, i64::MAX as f64);
    }

    #[test]
    fn boundary_media_records_and_native_report_are_exact_and_finite() {
        use aiperf_core::model::metrics::report::MediaFetchCounters;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("media_records.jsonl");
        let mut agg = MediaFetchAggregator::new(true);
        let zero = agg
            .ingest(&record(
                "rid=negative&mi=0&td=18446744073709551615",
                0,
                10,
                10,
            ))
            .unwrap();
        let max = agg
            .ingest(&record("rid=positive&mi=0&td=0", u64::MAX, 10, 10))
            .unwrap();

        let mut writer = MediaRecordWriter::create(&path).unwrap();
        writer.write(&zero).unwrap();
        writer.write(&max).unwrap();
        writer.flush().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let jsonl_ttmf: Vec<i64> = text
            .lines()
            .map(|line| {
                let record: serde_json::Value = serde_json::from_str(line).unwrap();
                record["time_to_media_fetch_ns"].as_i64().unwrap()
            })
            .collect();
        assert_eq!(jsonl_ttmf, vec![0, i64::MAX]);

        let summary = agg.finish();
        assert_eq!(summary.negative_ttmf, 1);
        let stats = summary.distributions.time_to_media_fetch.as_ref().unwrap();
        assert_eq!(stats.count, 2);
        assert_eq!(stats.min.as_f64(), Some(0.0));
        assert_eq!(stats.max.as_f64(), Some(i64::MAX as f64));
        assert!(stats.avg.as_f64().is_some_and(f64::is_finite));
        assert!(stats.sum.as_f64().is_some_and(f64::is_finite));
        assert!(stats.std.is_some_and(f64::is_finite));
        assert!(
            stats
                .percentiles
                .values()
                .all(|value| value.as_f64().is_some_and(f64::is_finite))
        );
        summary
            .distributions
            .validate_counters(&MediaFetchCounters {
                total_fetches: summary.total_fetches,
                completed_fetches: summary.completed_fetches,
                incomplete_fetches: summary.incomplete_fetches,
                unmatched: summary.unmatched,
                negative_ttmf: summary.negative_ttmf,
            })
            .unwrap();
    }

    #[test]
    fn empty_aggregator_yields_no_metrics() {
        let summary = MediaFetchAggregator::new(true).finish();
        assert!(summary.distributions.into_metrics().is_empty());
        assert_eq!(summary.total_fetches, 0);
    }

    #[test]
    fn writer_close_flushes_and_syncs_each_json_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("media_records.jsonl");
        let mut agg = MediaFetchAggregator::new(true);
        let r0 = agg
            .ingest(&record("rid=A&mi=0&td=1000", 1300, 40, 100))
            .unwrap();
        let r1 = agg
            .ingest(&record("rid=A&mi=1&td=1000", 1500, 60, 200))
            .unwrap();

        let mut writer = MediaRecordWriter::create(&path).unwrap();
        writer.write(&r0).unwrap();
        writer.write(&r1).unwrap();
        writer.close().unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        let first: MediaRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(first.rid, "A");
        assert_eq!(first.mi, 0);
        assert_eq!(first.time_to_media_fetch_ns, Some(300));
        let second: MediaRecord = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(second.mi, 1);
        assert_eq!(second.bytes, 200);
    }

    #[cfg(unix)]
    #[test]
    fn writer_close_propagates_flush_failure() {
        let mut agg = MediaFetchAggregator::new(true);
        let row = agg
            .ingest(&record("rid=A&mi=0&td=1000", 1300, 40, 100))
            .unwrap();
        let mut writer = MediaRecordWriter::create(Path::new("/dev/full")).unwrap();
        writer.write(&row).unwrap();

        let error = writer
            .close()
            .expect_err("/dev/full must reject the close-time buffered flush");
        assert!(
            error.raw_os_error().is_some(),
            "the close error must preserve the operating-system failure: {error}"
        );
    }

    #[test]
    fn writer_close_propagates_close_only_failure() {
        const INJECTED_CLOSE_ERROR: i32 = 11_001;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("media_records.jsonl");
        let mut agg = MediaFetchAggregator::new(true);
        let row = agg
            .ingest(&record("rid=A&mi=0&td=1000", 1300, 40, 100))
            .unwrap();
        let mut writer = MediaRecordWriter::create(&path).unwrap();
        writer.write(&row).unwrap();

        let error = writer
            .close_with(|handle| {
                // Release the real owned handle before injecting a delayed
                // close-only failure. This neither leaks nor double-closes it.
                platform_close(handle).expect("release the injected close handle");
                Err(io::Error::from_raw_os_error(INJECTED_CLOSE_ERROR))
            })
            .expect_err("a close-only error must fail the writer after flush and sync");
        assert_eq!(error.raw_os_error(), Some(INJECTED_CLOSE_ERROR));

        let text = std::fs::read_to_string(path).unwrap();
        let persisted: MediaRecord = serde_json::from_str(text.trim_end()).unwrap();
        assert_eq!(persisted, row);
    }

    #[test]
    fn media_row_without_completion_is_rejected_instead_of_assuming_completion() {
        // A row without `completed`: its completion is unknown, not evidence
        // that the transfer reached its terminal end.
        let incomplete = serde_json::json!({
            "rid": "incomplete-rid",
            "mi": 0,
            "path": "/content/images/incomplete.png",
            "status": 200,
            "bytes": 128,
            "time_to_media_fetch_ns": 300,
            "serving_latency_ns": 40,
            "time_to_first_byte_ns": 20,
            "time_to_first_body_byte_ns": 25,
            "transfer_duration_ns": 10
        });
        let error = serde_json::from_value::<MediaRecord>(incomplete)
            .expect_err("a row without completion state must not acquire completed=true");
        assert!(
            error.to_string().contains("missing field `completed`"),
            "unexpected decode error: {error}"
        );
    }
    #[test]
    fn virtual_clock_omits_wall_clock_time_to_fetch() {
        // Dispatch and arrival are both wall-clock reads. On a virtual clock
        // neither is on the run timeline, so the value is withheld rather than
        // reported as a real latency the run cannot reproduce.
        let mut agg = MediaFetchAggregator::new(false);
        let rec = agg
            .ingest(&record("rid=A&mi=0&td=5000", 4000, 10, 10))
            .unwrap();
        assert_eq!(rec.time_to_media_fetch_ns, None);
        assert_eq!(agg.finish().negative_ttmf, 0);

        let mut agg = MediaFetchAggregator::new(false);
        agg.ingest(&record("rid=A&mi=0&td=1000", 1300, 10, 10))
            .unwrap();
        let summary = agg.finish();
        assert!(
            summary.distributions.time_to_media_fetch.is_none(),
            "a virtual-clock run has no time_to_media_fetch distribution"
        );
        // The remaining, server-monotonic distributions still fold and carry
        // the matched-fetch population used by terminal validation.
        assert!(summary.distributions.media_serving_latency.is_some());
        summary
            .distributions
            .validate_counters(&aiperf_core::model::metrics::report::MediaFetchCounters {
                total_fetches: summary.total_fetches,
                completed_fetches: summary.completed_fetches,
                incomplete_fetches: summary.incomplete_fetches,
                unmatched: summary.unmatched,
                negative_ttmf: summary.negative_ttmf,
            })
            .unwrap();
        assert_eq!(summary.distributions.into_metrics().len(), 5);

        let line =
            serde_json::to_value(agg_record_for_serialization("rid=A&mi=0&td=1000", 1300)).unwrap();
        assert!(
            line.get("time_to_media_fetch_ns").is_none(),
            "the artifact row must omit the field, not null it: {line}"
        );
    }

    /// Build one `MediaRecord` through the aggregator for serialization checks.
    fn agg_record_for_serialization(query: &str, arrival: u64) -> MediaRecord {
        MediaFetchAggregator::new(false)
            .ingest(&record(query, arrival, 10, 10))
            .unwrap()
    }
}
