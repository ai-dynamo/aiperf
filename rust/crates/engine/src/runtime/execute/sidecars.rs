// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native sidecar resource factories, media ingestion, and run-artifact creation.

#[cfg(feature = "otel")]
use crate::capture::execute::otel_stream::NativeOtelLiveStreamingRun;

use crate::content_server::ContentServerFactory;
use crate::content_server::{
    ContentRecordSender, ContentRequestRecord, ContentServerConfig, ContentServerRuntime,
    MediaFetchAggregator, MediaMetricsSummary, MediaRecord, MediaRecordWriter,
    NativeContentServerFactory,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClockAnchor;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::distributed::WorkerGroupPartition;
use aiperf_core::model::metrics::MetricsConfig;
#[cfg(test)]
use aiperf_core::model::metrics::{MediaFetchCounters, NativeReport, RunOutcome};
use aiperf_core::model::report::oracle_log::records::RecordExportEnabled;
use aiperf_core::model::report::oracle_log::telemetry::GpuTelemetryExportEnabled;
use aiperf_core::model::report::oracle_log::telemetry::TelemetryStreamingDisabled;
#[cfg(test)]
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_results::records::{OutputsArtifact, OutputsWallClock};
use anyhow::Context;
use anyhow::{Result, anyhow};
use async_trait::async_trait;
use std::{
    cmp::Reverse,
    collections::BinaryHeap,
    fs::File,
    io::{self, BufRead, BufReader},
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};
use {
    crate::capture::gpu_telemetry::GpuTelemetryRun,
    crate::capture::live_streaming::LiveResultsSink,
    crate::capture::network_latency::NetworkLatencyRun,
    crate::capture::server_metrics::ServerMetricsRun,
    crate::phase::execute::dataset_build::artifact_path,
    crate::phase::execute::plan::NativeWorkloadPlan,
    crate::runtime::execute::entrypoints::materialize_user_files,
    crate::runtime::extensions::AIPerfRegistry,
};

/// Startup seam for native sidecar resources.
///
/// Preparation runs on the coordinator's `LocalSet` and must return the exact
/// Clock/anchor later given to scheduling and HTTP execution. A distribution
/// can replace resource construction without changing artifact ownership or
/// phase execution.
#[async_trait(?Send)]
pub(crate) trait NativeSidecarResourceFactory: std::fmt::Debug + Send + Sync {
    /// Prepare the complete run-owned bundle without creating local artifacts.
    ///
    /// The `clock` and `real_clock_anchor` are constructed once at the native
    /// driver layer (real vs virtual chosen there) and threaded in, so the
    /// bundle returns the exact clock scheduling and HTTP execution will use;
    /// the factory does not create a separate clock.
    async fn prepare(
        &self,
        run: &NativeWorkloadPlan,
        clock: Rc<dyn Clock>,
        real_clock_anchor: RealClockAnchor,
        registry: &AIPerfRegistry,
    ) -> Result<PreparedNativeSidecarResources>;
}

/// Built-in native sidecar resource composition.
#[derive(Debug)]
pub(crate) struct BuiltinNativeSidecarResourceFactory;

/// Resources prepared before the exclusive artifact target is created.
///
/// The bundle owns cleanup order and retains every path/fact derived during
/// preparation so execution never reopens the authored sidecar configuration.
pub(crate) struct PreparedNativeSidecarResources {
    /// Retained coordinator results capability; never recreated from artifact_dir.
    pub(crate) results_root: Option<Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>>,
    /// Ordinary output admission; the outer run retains thread/join custody.
    pub(crate) output_worker: Option<crate::kernel::output_worker::OutputWorkerHandle>,
    /// Reserved native shard trees; cleaned only after the outer writer joins.
    pub(crate) shard_artifacts: crate::capture::shard_artifacts::ShardArtifactDirectories,
    pub(crate) real_clock_anchor: RealClockAnchor,
    /// The run's single UTC pairing on the raw clock timeline, captured once
    /// (per `Clock::capture_utc_anchor`) and shared by live OTLP and the
    /// `outputs.json` writers and summary run times. `None` for a virtual clock,
    /// or when capture failed and no fatal consumer needed it.
    pub(crate) run_utc_anchor: Option<UtcMonotonicAnchor>,
    pub(crate) clock: Rc<dyn Clock>,
    pub(crate) content_server: Option<Box<dyn ContentServerRuntime>>,
    pub(crate) gpu_telemetry: Option<GpuTelemetryRun>,
    pub(crate) network_latency: Option<NetworkLatencyRun>,
    pub(crate) server_metrics: Option<ServerMetricsRun>,
    /// Bounded, explicitly degraded request checkpoint stream owned by this worker group.
    pub(crate) request_checkpoint: Option<
        std::sync::Arc<dyn aiperf_results::records::request_checkpoint::RequestCheckpointSink>,
    >,
    pub(crate) server_profiler:
        Option<Rc<crate::capture::control_hooks::ServerProfilerCoordinator>>,
    #[cfg(feature = "otel")]
    pub(crate) native_otel: Option<NativeOtelLiveStreamingRun>,
    #[cfg(feature = "mlflow")]
    pub(crate) native_mlflow: Option<crate::capture::execute::mlflow_stream::NativeMlflowLiveRun>,
    pub(crate) gpu_records_path: Option<PathBuf>,
    pub(crate) network_latency_records_path: Option<PathBuf>,
    pub(crate) server_metrics_jsonl_path: Option<PathBuf>,
    /// Private streamed history consumed by the distributed controller.
    pub(crate) server_metrics_history_path: PathBuf,
    pub(crate) stream_server_metrics_history: bool,
    pub(crate) server_metrics_parquet_wire_path: Option<PathBuf>,
    /// Dedicated OS thread folding content records and owning every media
    /// filesystem operation. Joined only after its completion channel reports
    /// that no blocking write remains in flight.
    pub(crate) media_handle: Option<MediaDrainHandle>,
    /// This process's own handle on the media-record lane, dropped at finalize
    /// so the aggregator's drain loop sees the lane close and can finish.
    pub(crate) media_record_sender: Option<crate::content_server::ContentRecordSender>,
    /// The media records artifact path this process's writer streams to, set
    /// when the media wiring ran (the primary worker group with a serving
    /// root). Retained past `finalize_media_metrics` so the distributed ship
    /// list can still name the file after the drain handle is taken.
    #[cfg(feature = "distributed")]
    pub(crate) media_records_path: Option<PathBuf>,
}

/// Artifact filename for per-fetch media records. `pub`, not `pub(crate)`: the
/// distributed controller derives its upload allowlist and same-host
/// concatenation set from this one name, so writer (here) and collector must
/// share the constant rather than restating the layout.
pub const MEDIA_RECORDS_FILENAME: &str = "media_records.jsonl";

/// Liveness bound between completed media-drain records during finalization.
/// This is not a total drain deadline or a throughput requirement: every
/// completed record restarts the wait, so a healthy backlog can take arbitrarily
/// long. Five seconds covers ordinary buffered/network-filesystem write delays
/// while bounding a genuinely stalled finalization. The separate Closing state
/// pauses this deadline entirely: close latency is not a stall, and close errors
/// remain fatal. If no record completes for that long, the run fails rather than
/// shipping a partial artifact as complete; that is the deliberate residual
/// tradeoff, not a claim that slower I/O is bad.
const MEDIA_DRAIN_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Clone, Copy, Debug)]
enum MediaDrainProgress {
    RecordIngested,
    /// Flush/sync/close is in flight. This pauses the idle deadline rather than
    /// turning a healthy slow filesystem into a failed run.
    Closing,
    ArtifactFlushed,
}

/// Completion, progress, and thread custody for the synchronous media drain.
/// The raw OS thread does not belong to Tokio's blocking pool, so its filesystem
/// calls cannot stall the async executor's idle-deadline handling. Successful
/// finalization joins the thread only after the writer has reported completion,
/// when the join cannot block on filesystem I/O.
pub(crate) struct MediaDrainHandle {
    completion: tokio::sync::oneshot::Receiver<Result<MediaMetricsSummary>>,
    /// Coalesced latest progress, not an unbounded per-record queue. Consuming
    /// one notification resets the same idle deadline regardless of how many
    /// records arrived since the previous notification.
    progress: tokio::sync::watch::Receiver<Option<MediaDrainProgress>>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl MediaDrainHandle {
    fn spawn(
        drain: impl FnOnce(
            tokio::sync::watch::Sender<Option<MediaDrainProgress>>,
        ) -> Result<MediaMetricsSummary>
        + Send
        + 'static,
    ) -> Result<Self> {
        let (completion_tx, completion) = tokio::sync::oneshot::channel();
        let (progress_tx, progress) = tokio::sync::watch::channel(None);
        let thread = std::thread::Builder::new()
            .name("aiperf-media-drain".into())
            .spawn(move || {
                let result = drain(progress_tx);
                // Finalization may have timed out and dropped the receiver. The
                // writer still finishes its owned I/O before this thread exits.
                let _ = completion_tx.send(result);
            })
            .context("spawning media-record drain thread")?;
        Ok(Self {
            completion,
            progress,
            thread: Some(thread),
        })
    }

    fn join(mut self) -> Result<()> {
        self.thread
            .take()
            .context("media-record drain thread handle is absent")?
            .join()
            .map_err(|_| anyhow!("media-record drain thread panicked"))
    }
}

fn spawn_media_drain(
    path: PathBuf,
    record_rx: tokio::sync::mpsc::UnboundedReceiver<ContentRequestRecord>,
    measure_time_to_fetch: bool,
) -> Result<MediaDrainHandle> {
    MediaDrainHandle::spawn(move |progress| {
        run_media_drain(path, record_rx, measure_time_to_fetch, progress)
    })
}

/// The content-server origin to tag media URLs with, or `None` when no server
/// publishes files this run (media stays inline, nothing to correlate).
pub(crate) fn content_server_media_base(run: &NativeWorkloadPlan) -> Result<Option<Arc<str>>> {
    Ok(run
        .sidecars
        .content_server()?
        .filter(|spec| spec.content_dir.is_some())
        .map(|spec| Arc::from(spec.base_url())))
}

/// The media-record lane the content server publishes into.
///
/// Unbounded on purpose, and the single constructor for it so a test can hold
/// the production wiring to that: only an unbounded lane can accept a record
/// while the aggregator is behind. A bounded lane would fail a healthy run with
/// "media record queue overflowed" once its capacity was pending. Failing a
/// healthy run because an aggregator fell behind is the
/// defect the lane exists to avoid, so the trade is memory — a slow aggregator
/// or filesystem accumulates the backlog until the final drain. The record type
/// is an unbounded sender, so re-bounding the lane requires changing this
/// signature rather than only its capacity.
fn media_record_lane() -> (
    ContentRecordSender,
    tokio::sync::mpsc::UnboundedReceiver<ContentRequestRecord>,
) {
    let (record_tx, record_rx) = tokio::sync::mpsc::unbounded_channel();
    (ContentRecordSender::new(record_tx), record_rx)
}

/// Full artifact rows held by one external-sort chunk. The metric samples and
/// unbounded observation lane are separate; this bounds only the additional
/// retention introduced to make the JSONL byte order deterministic.
const MEDIA_SPOOL_CHUNK_RECORDS: usize = 1024;
/// Maximum chunk readers open at once during an external merge pass.
const MEDIA_SPOOL_MERGE_FAN_IN: usize = 32;

/// Drain the media-record lane until every sender is dropped, which happens when
/// the content server is shut down at the finalize tail, and return the folded
/// summary. This flushes observed transfers, not expected future or
/// cancelled/evicted-backend fetches. The function runs on its dedicated OS
/// thread: file creation, every buffered write, flush, sync, and close stay off
/// the async executor so a blocked filesystem cannot stall timeout handling.
fn run_media_drain(
    path: PathBuf,
    record_rx: tokio::sync::mpsc::UnboundedReceiver<ContentRequestRecord>,
    measure_time_to_fetch: bool,
    progress: tokio::sync::watch::Sender<Option<MediaDrainProgress>>,
) -> Result<MediaMetricsSummary> {
    run_media_drain_with_spool_limits(
        path,
        record_rx,
        measure_time_to_fetch,
        progress,
        MEDIA_SPOOL_CHUNK_RECORDS,
        MEDIA_SPOOL_MERGE_FAN_IN,
    )
}

fn next_spool_record(reader: &mut impl BufRead) -> io::Result<Option<MediaRecord>> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    serde_json::from_str(&line)
        .map(Some)
        .map_err(io::Error::other)
}

/// Merge already sorted chunks while holding only one row per input. The record
/// itself is the heap key: `(rid, mi)` is not unique, so the derived order over
/// every remaining field is required for deterministic duplicate-key output.
fn merge_sorted_chunks(
    paths: &[PathBuf],
    mut emit: impl FnMut(&MediaRecord) -> io::Result<()>,
) -> io::Result<()> {
    let mut readers = paths
        .iter()
        .map(|path| File::open(path).map(BufReader::new))
        .collect::<io::Result<Vec<_>>>()?;
    let mut heap = BinaryHeap::new();
    for (index, reader) in readers.iter_mut().enumerate() {
        if let Some(record) = next_spool_record(reader)? {
            heap.push(Reverse((record, index)));
        }
    }
    while let Some(Reverse((record, index))) = heap.pop() {
        emit(&record)?;
        if let Some(next) = next_spool_record(&mut readers[index])? {
            heap.push(Reverse((next, index)));
        }
    }
    Ok(())
}

fn write_spool_chunk(
    records: &mut Vec<MediaRecord>,
    spool_dir: &Path,
    chunk_index: usize,
    progress: &tokio::sync::watch::Sender<Option<MediaDrainProgress>>,
) -> io::Result<PathBuf> {
    records.sort();
    let path = spool_dir.join(format!("media-records-{chunk_index}.jsonl"));
    let mut writer = MediaRecordWriter::create(&path)?;
    for record in records.iter() {
        writer.write(record)?;
        let _ = progress.send(Some(MediaDrainProgress::RecordIngested));
    }
    writer.close()?;
    records.clear();
    Ok(path)
}

fn run_media_drain_with_spool_limits(
    path: PathBuf,
    mut record_rx: tokio::sync::mpsc::UnboundedReceiver<ContentRequestRecord>,
    measure_time_to_fetch: bool,
    progress: tokio::sync::watch::Sender<Option<MediaDrainProgress>>,
    chunk_records: usize,
    merge_fan_in: usize,
) -> Result<MediaMetricsSummary> {
    debug_assert!(chunk_records > 0);
    debug_assert!(merge_fan_in >= 2);
    let mut aggregator = MediaFetchAggregator::new(measure_time_to_fetch);
    let mut writer = MediaRecordWriter::create(&path)
        .with_context(|| format!("creating media_records artifact {}", path.display()))?;
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let spool_dir = tempfile::tempdir_in(parent)
        .with_context(|| format!("creating media-record spool in {}", parent.display()))?;
    let mut chunks = Vec::new();
    let mut next_chunk = 0_usize;
    let mut records = Vec::with_capacity(chunk_records);
    while let Some(record) = record_rx.blocking_recv() {
        if let Some(media_record) = aggregator.ingest(&record) {
            records.push(media_record);
            if records.len() == chunk_records {
                chunks.push(
                    write_spool_chunk(&mut records, spool_dir.path(), next_chunk, &progress)
                        .with_context(|| "writing sorted media-record spool chunk".to_owned())?,
                );
                next_chunk += 1;
            }
        }
        let _ = progress.send(Some(MediaDrainProgress::RecordIngested));
    }
    if !records.is_empty() {
        chunks.push(
            write_spool_chunk(&mut records, spool_dir.path(), next_chunk, &progress)
                .with_context(|| "writing final sorted media-record spool chunk".to_owned())?,
        );
        next_chunk += 1;
    }

    // Bounded fan-in keeps descriptor use bounded even for a long run. Retired
    // inputs are deleted after each successful pass; TempDir handles every
    // early-error path and the final cleanup.
    while chunks.len() > 1 {
        let mut merged = Vec::new();
        for group in chunks.chunks(merge_fan_in) {
            if group.len() == 1 {
                merged.push(group[0].clone());
                continue;
            }
            let output = spool_dir
                .path()
                .join(format!("media-records-{next_chunk}.jsonl"));
            next_chunk += 1;
            let mut chunk_writer = MediaRecordWriter::create(&output)
                .with_context(|| "creating merged media-record spool chunk".to_owned())?;
            merge_sorted_chunks(group, |record| {
                chunk_writer.write(record)?;
                let _ = progress.send(Some(MediaDrainProgress::RecordIngested));
                Ok(())
            })
            .with_context(|| "merging media-record spool chunks".to_owned())?;
            chunk_writer
                .close()
                .with_context(|| "closing merged media-record spool chunk".to_owned())?;
            for input in group {
                std::fs::remove_file(input).with_context(|| {
                    format!("retiring merged media-record spool {}", input.display())
                })?;
            }
            merged.push(output);
        }
        chunks = merged;
    }
    merge_sorted_chunks(&chunks, |record| {
        writer.write(record)?;
        let _ = progress.send(Some(MediaDrainProgress::RecordIngested));
        Ok(())
    })
    .with_context(|| format!("writing media_records artifact {}", path.display()))?;
    // Close gets its own state: filesystem latency here is not evidence of a
    // stalled drain. Errors still fail finalization, but no timeout applies.
    let _ = progress.send(Some(MediaDrainProgress::Closing));
    writer
        .close()
        .with_context(|| format!("closing media_records artifact {}", path.display()))?;
    // No filesystem work remains after this marker. Distribution finalization
    // is CPU work on the dedicated thread and has no elapsed-time ceiling.
    let _ = progress.send(Some(MediaDrainProgress::ArtifactFlushed));
    Ok(aggregator.finish())
}

/// Ingest one content record into the aggregator and stream its row. Ingestion
/// (and thus metric folding) always happens; the row is written only when the
/// artifact writer is available. Artifact write failures are returned so the
/// run cannot report success with incomplete per-fetch evidence.
///
/// The production drain spools rows to order them, so this immediate-write
/// helper serves the focused record tests.
#[cfg(test)]
pub(crate) fn ingest_media_record(
    aggregator: &mut MediaFetchAggregator,
    writer: Option<&mut MediaRecordWriter>,
    record: &ContentRequestRecord,
) -> Result<()> {
    if let Some(media_record) = aggregator.ingest(record)
        && let Some(writer) = writer
    {
        writer.write(&media_record)?;
    }
    Ok(())
}

#[async_trait(?Send)]
impl NativeSidecarResourceFactory for BuiltinNativeSidecarResourceFactory {
    async fn prepare(
        &self,
        run: &NativeWorkloadPlan,
        clock: Rc<dyn Clock>,
        real_clock_anchor: RealClockAnchor,
        registry: &AIPerfRegistry,
    ) -> Result<PreparedNativeSidecarResources> {
        let endpoint_urls = run.endpoint.default_urls()?;
        let content_server_spec = run.sidecars.content_server()?;
        let gpu_spec = run.sidecars.gpu_telemetry()?;
        let network_spec = run.sidecars.network_latency()?;
        let server_spec = run.sidecars.server_metrics()?;
        #[cfg(feature = "otel")]
        let live_spec = run.sidecars.live_streaming()?;
        #[cfg(not(feature = "otel"))]
        let _ = registry;
        #[cfg(feature = "otel")]
        let live_otel_spec = live_spec
            .filter(|spec| crate::capture::live_streaming::has_native_otel_stream(&spec.otel));
        #[cfg(feature = "otel")]
        let needs_live_otel_anchor = live_otel_spec.is_some();
        #[cfg(not(feature = "otel"))]
        let needs_live_otel_anchor = false;
        // Capture the run's one UTC anchor here, on the raw clock timeline, for
        // every real clock. A virtual clock has no wall clock, so its consumers
        // get none: live OTLP refuses virtual runs, `outputs.json` writes null
        // wall-clock fields, the records.jsonl rich `trace_data` projection omits
        // its wall-clock timestamps, and the summary omits
        // `start_time`/`end_time`. A failed capture is fatal when `outputs.json`,
        // live OTLP, or JSONL/Parquet record dating needs the anchor. The caller
        // separately refuses missing authority for selected real-clock native
        // accuracy before readiness/dispatch; strict-wire evaluators do not need
        // that projection. Without a required consumer, only summary times are lost.
        let needs_run_utc_anchor = run.artifacts.outputs_path.is_some()
            || needs_live_otel_anchor
            || run.artifacts.records_path.is_some()
            || run.artifacts.records_parquet_path.is_some();
        let run_utc_anchor = if clock.is_virtual() {
            None
        } else {
            match clock.capture_utc_anchor(None, 1_000_000_000) {
                Ok(anchor) => Some(anchor),
                Err(error) if needs_run_utc_anchor => {
                    return Err(anyhow::Error::new(error).context("capturing the run UTC anchor"));
                }
                Err(error) => {
                    tracing::warn!(%error, "summary run times omitted: no run UTC anchor");
                    None
                }
            }
        };

        // These constructors and path checks cannot start phase tasks. Finish
        // every fallible local step before supervising a GPU/live child.
        let network_latency = network_spec
            .map(|spec| {
                NetworkLatencyRun::new(&run.benchmark_id, spec, endpoint_urls, clock.clone())
            })
            .transpose()?;
        if network_spec.is_none() {
            crate::capture::network_latency::warn_if_rtt_override_ignored();
        }
        let server_metrics = match server_spec {
            Some(spec) => {
                let aiperf_workloads::scheduling::endpoint_plan::CanonicalEndpointPlan::Prepared(
                    profiles,
                ) = &run.endpoint;
                let endpoint =
                    aiperf_workloads::scheduling::endpoint_plan::default_prepared_endpoint_profile(
                        profiles,
                    )?;
                ServerMetricsRun::prepare(spec, clock.clone(), Some(endpoint), run_utc_anchor)
                    .await?
            }
            None => None,
        };
        let gpu_records_path = gpu_spec
            .map(|spec| {
                artifact_path(
                    &run.artifact_dir,
                    &spec.records_path,
                    "gpu_telemetry.records_path",
                )
            })
            .transpose()?;
        let network_latency_records_path = network_spec
            .and_then(|spec| spec.probe.as_ref())
            .map(|probe| {
                artifact_path(
                    &run.artifact_dir,
                    &probe.records_path,
                    "network_latency.probe.records_path",
                )
            })
            .transpose()?;
        let server_metrics_jsonl_path = server_spec
            .and_then(|spec| spec.jsonl_path.as_ref())
            .map(|path| artifact_path(&run.artifact_dir, path, "server_metrics.jsonl_path"))
            .transpose()?;
        let server_metrics_parquet_wire_path = server_spec
            .and_then(|spec| spec.parquet_wire_path.as_ref())
            .map(|path| artifact_path(&run.artifact_dir, path, "server_metrics.parquet_wire_path"))
            .transpose()?;
        let server_metrics_history_path = artifact_path(
            &run.artifact_dir,
            Path::new(aiperf_workloads::input::execution_input::SERVER_METRICS_HISTORY_FILENAME),
            "server_metrics.history_path",
        )?;
        let mut media_handle = None;
        let mut media_record_sender = None;
        #[cfg(feature = "distributed")]
        let mut media_records_path = None;
        // Serving is primary-group-owned even though every group prepares the
        // spec: nonprimary groups publish references to the primary's URLs and
        // must not bind the authored host/port (a same-host collision) or
        // persist a second copy. The primacy bit comes from the trusted
        // worker-group partition identity, not from authored content.
        let content_server = match content_server_spec {
            Some(spec) if crate::kernel::distributed_hooks::is_primary_worker_group() => {
                // Wire media-fetch metrics only when the server publishes files
                // (a content dir is set); otherwise media stays inline, no URLs
                // are fetched, and there is nothing to correlate.
                let record_sink = if spec.content_dir.is_some() {
                    let path = artifact_path(
                        &run.artifact_dir,
                        Path::new(MEDIA_RECORDS_FILENAME),
                        "media_records",
                    )?;
                    #[cfg(feature = "distributed")]
                    {
                        media_records_path = Some(path.clone());
                    }
                    let (record_sender, record_rx) = media_record_lane();
                    // Dispatch-to-arrival pairs wall-clock reads at both ends, so
                    // a virtual clock has no honest value to report.
                    let handle = spawn_media_drain(path, record_rx, !clock.is_virtual())
                        .context("starting media-record drain")?;
                    media_handle = Some(handle);
                    media_record_sender = Some(record_sender.clone());
                    Some(record_sender)
                } else {
                    None
                };
                Some(
                    NativeContentServerFactory::default()
                        .start(ContentServerConfig {
                            host: spec.host.clone(),
                            port: spec.port,
                            content_dir: spec.content_dir.clone(),
                            max_tracked_records: spec.max_tracked_records,
                            record_sink,
                        })
                        .await
                        .context("starting native content server")?,
                )
            }
            // Nonprimary worker group: the spec is present so the publisher can
            // mint references, but this group neither serves nor records fetches.
            Some(_) | None => None,
        };

        // The oracle's export processors announce their files when the records
        // manager builds them, before the GPU telemetry manager probes its
        // sources.
        if let Some(path) = &gpu_records_path {
            aiperf_core::oracle_log!(GpuTelemetryExportEnabled {
                path: &oracle_display_path(path),
            });
        }
        if let Some(records_path) = &run.artifacts.records_path {
            let path = artifact_path(&run.artifact_dir, records_path, "records_path")?;
            aiperf_core::oracle_log!(RecordExportEnabled {
                path: &oracle_display_path(&path),
            });
        }
        let gpu_telemetry = match gpu_spec {
            Some(spec) => Some(GpuTelemetryRun::new(spec, clock.clone()).await?),
            None => None,
        };
        // Both telemetry JSONL artifacts date rows on the run's UTC anchor, so
        // they join server-metrics rows and external systems.
        if let Some(gpu_telemetry) = &gpu_telemetry {
            gpu_telemetry.set_utc_anchor(run_utc_anchor);
        }
        if let Some(network_latency) = &network_latency {
            network_latency.set_utc_anchor(run_utc_anchor);
        }
        #[cfg(feature = "otel")]
        let native_otel = live_otel_spec
            .map(|spec| {
                // Fail closed against an `AIPerfRegistry` composed without
                // `BuiltinOtelLiveServices`: a run that asked for live OTLP is
                // rejected here rather than silently emitting nothing.
                let factory = registry
                    .otel_live_service(aiperf_results::export::otel::OTEL_LIVE_SERVICE_ID)
                    .ok_or_else(|| {
                        anyhow!(
                            "native live OTLP requires the `{}` live-service factory capability",
                            aiperf_results::export::otel::OTEL_LIVE_SERVICE_ID
                        )
                    })?;
                let anchor = run_utc_anchor.ok_or_else(|| {
                    anyhow!(
                        "native live OTLP does not support virtual-clock runs; {}",
                        crate::capture::execute::VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY
                    )
                })?;
                NativeOtelLiveStreamingRun::prepare(
                    factory.as_ref(),
                    spec,
                    clock.clone(),
                    crate::capture::execute::otel_stream::OtelRunTimeline {
                        anchor,
                        origin_ns: clock.now_ns(),
                    },
                    crate::capture::execute::otel_stream::native_otel_resource_attributes_for_run(
                        &run.benchmark_id,
                        &run.models,
                        &run.endpoint,
                        spec,
                    )?,
                    &crate::capture::execute::otel_stream::native_otel_endpoint_urls_for_run(
                        &run.endpoint,
                    )?,
                    run.workers,
                    run.endpoint.run_capabilities(
                        aiperf_workloads::scheduling::endpoint_plan::is_fixed_schedule(&run.phases),
                        registry.endpoints(),
                    )?,
                )
            })
            .transpose()?;
        #[cfg(feature = "otel")]
        let is_native_otel_enabled = native_otel.is_some();
        #[cfg(not(feature = "otel"))]
        let is_native_otel_enabled = false;
        #[cfg(feature = "mlflow")]
        let is_mlflow_live_wanted = run.export.mlflow.enabled
            && run.export.mlflow.tracking_uri.is_some()
            && aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_none();
        #[cfg(feature = "mlflow")]
        let native_mlflow = (is_mlflow_live_wanted && {
            // A virtual clock's driver advances virtual time to the next
            // scheduled event whenever the body is idle, and it never turns an
            // IO reactor. Live initialization can therefore never complete —
            // a REST tracking server is never answered, and a FileStore's
            // `spawn_blocking` completion is never delivered — so it would only
            // reach its export deadline, report a timeout for work that never
            // happened, and (for `file://`) leave a stray run directory behind.
            // Skip the attempt and say why, naming the remedy.
            let reachable =
                crate::capture::execute::mlflow_stream::is_live_reachable_on_clock(&clock);
            if !reachable {
                tracing::warn!(
                    "native MLflow live streaming is skipped on a virtual clock: \
                     the virtual driver never turns an IO reactor, so neither a \
                     REST tracking server nor a local FileStore can be \
                     initialized. The final export still runs. For live MLflow, {}.",
                    crate::capture::execute::VIRTUAL_CLOCK_LIVE_EXPORT_REMEDY
                );
            }
            reachable
        })
        .then(|| {
            crate::capture::execute::mlflow_stream::NativeMlflowLiveRun::prepare(
                run.export.mlflow.clone(),
                crate::runtime::coordinator::export_artifact_dir(&run.artifact_dir),
                clock.clone(),
                run.workers,
            )
        });
        tracing::debug!(
            worker_group_id = ?aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env()
                .map(|partition| partition.worker_group_id()),
            is_native_otel_enabled,
            "resolved native OTLP live streamer"
        );
        // The oracle's live telemetry processor declines when neither an OTLP
        // metrics URL nor MLflow live streaming is configured.
        if !is_native_otel_enabled && !run.export.mlflow.enabled {
            aiperf_core::oracle_log!(TelemetryStreamingDisabled);
        }
        let stream_server_metrics_history = registry
            .distributed_hooks()
            .is_none_or(|hooks| hooks.stream_server_metrics_history());
        let request_checkpoint =
            if aiperf_workloads::input::execution_input::request_checkpoint_enabled(
                run.artifacts.records_path.is_some(),
            )? && aiperf_workloads::timing::phase::record_checkpoint_interval_ns()? > 0
            {
                match registry.distributed_hooks() {
                    Some(hooks) => {
                        match hooks
                            .request_checkpoint_sink_from_env(&run.benchmark_id, clock.clone())
                        {
                            Ok(sink) => sink,
                            Err(error) => {
                                tracing::warn!(
                                    %error,
                                    "request checkpoint transport setup failed; continuing canonical request export"
                                );
                                None
                            }
                        }
                    }
                    None => None,
                }
            } else {
                None
            };
        Ok(PreparedNativeSidecarResources {
            results_root: None,
            output_worker: None,
            shard_artifacts: Default::default(),
            real_clock_anchor,
            run_utc_anchor,
            clock,
            content_server,
            gpu_telemetry,
            network_latency,
            server_metrics,
            request_checkpoint,
            server_profiler: None,
            #[cfg(feature = "otel")]
            native_otel,
            #[cfg(feature = "mlflow")]
            native_mlflow,
            gpu_records_path,
            network_latency_records_path,
            server_metrics_jsonl_path,
            server_metrics_history_path,
            stream_server_metrics_history,
            server_metrics_parquet_wire_path,
            media_handle,
            media_record_sender,
            #[cfg(feature = "distributed")]
            media_records_path,
        })
    }
}

/// Whether the request asks for any per-record artifact whose rows carry the
/// run-origin UTC mapping. `raw_path` is independently selectable, so a
/// raw-only run still needs the real-clock epoch mapping for its JSONL rows.
fn per_record_artifact_requested(
    artifacts: &aiperf_core::protocol::protocol_dto::ArtifactSpec,
) -> bool {
    artifacts.records_path.is_some()
        || artifacts.records_parquet_path.is_some()
        || artifacts.raw_path.is_some()
}

impl PreparedNativeSidecarResources {
    /// Prepare a selected processor over the retained results authority. The
    /// resolved existing outputs enablement authorizes processed response text;
    /// selecting a contract never enables outputs, raw capture, or uploads.
    pub(crate) fn selected_outputs(
        &self,
        request: &NativeWorkloadPlan,
        run_origin_ns: i64,
        config: MetricsConfig,
        fragment: aiperf_results::records::selected_outputs::FragmentPresence,
    ) -> Result<Option<Rc<crate::kernel::selected_outputs::SelectedOutputCapture>>> {
        if request.artifacts.profile_contract.unwrap_or_default()
            != aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12
            || request.artifacts.outputs_path.is_none()
        {
            return Ok(None);
        }
        let output_worker = self
            .output_worker
            .clone()
            .context("selected outputs lack the run-owned output worker")?;
        let wall_clock = self
            .run_utc_anchor
            .as_ref()
            .and_then(|anchor| OutputsWallClock::at_run_origin(anchor, run_origin_ns).ok());
        crate::kernel::selected_outputs::SelectedOutputCapture::prepare(
            self.results_root.clone(),
            &request.artifacts,
            wall_clock,
            config,
            request.artifacts.outputs_path.is_some(),
            fragment,
            output_worker,
        )
    }

    /// Bundle the request's `outputs.json` destination with the wall-clock
    /// mapping its rows need, rebased onto `run_origin_ns` — the origin the
    /// run's record timestamps are measured from. `None` when outputs are not
    /// requested.
    pub(crate) fn outputs_artifact(
        &self,
        request: &NativeWorkloadPlan,
        run_origin_ns: i64,
    ) -> Result<Option<OutputsArtifact>> {
        let Some(relative) = &request.artifacts.outputs_path else {
            return Ok(None);
        };
        let wall_clock = if self.clock.is_virtual() {
            OutputsWallClock::Virtual
        } else {
            let anchor = self.run_utc_anchor.as_ref().ok_or_else(|| {
                anyhow!("outputs.json on a real clock requires the run UTC anchor")
            })?;
            OutputsWallClock::at_run_origin(anchor, run_origin_ns)?
        };
        Ok(Some(OutputsArtifact {
            path: artifact_path(&request.artifact_dir, relative, "outputs_path")?,
            wall_clock,
        }))
    }

    /// Run-origin UTC mapping for JSONL/Parquet metadata and optional rich traces.
    /// Dating is independent of trace capture. Virtual clocks have no UTC;
    /// requested real-clock records require the anchor captured before dispatch.
    pub(crate) fn records_wall_clock(
        &self,
        request: &NativeWorkloadPlan,
        run_origin_ns: i64,
    ) -> Result<OutputsWallClock> {
        if self.clock.is_virtual() || !per_record_artifact_requested(&request.artifacts) {
            return Ok(OutputsWallClock::Virtual);
        }
        let anchor = self
            .run_utc_anchor
            .as_ref()
            .ok_or_else(|| anyhow!("records export on a real clock requires the run UTC anchor"))?;
        OutputsWallClock::at_run_origin(anchor, run_origin_ns)
    }

    /// Bind the checkpoint sink to this run's canonical projection context.
    pub(crate) fn request_checkpoint_capture(
        &self,
        request: &NativeWorkloadPlan,
        run_origin_ns: i64,
        config: MetricsConfig,
    ) -> Result<Option<crate::capture::execute::capture::RequestCheckpointCapture>> {
        self.request_checkpoint
            .clone()
            .map(|sink| {
                Ok::<_, anyhow::Error>(crate::capture::execute::capture::RequestCheckpointCapture {
                    sink,
                    config,
                    include_trace: request.artifacts.trace,
                    wall_clock: self.records_wall_clock(request, run_origin_ns)?,
                })
            })
            .transpose()
    }

    /// Close and verify the worker's checkpoint stream before terminal shipment.
    pub(crate) async fn finish_request_checkpoint(&self) -> Result<()> {
        match &self.request_checkpoint {
            Some(checkpoint) => {
                if let Err(error) = checkpoint.finish().await {
                    tracing::warn!(%error, "request checkpoint close failed; continuing canonical export");
                }
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Shut the content server down (releasing the record sender) so the drain
    /// thread reaches channel-close, then collect its finalized distributions.
    /// Returns `Ok(None)` when no drain is active, either because no media was
    /// wired or because a previous drain already completed or was cleared.
    /// Artifact create, write, close, thread failure, and idle-liveness errors
    /// return `Err`: they never degrade into `None` or successful counters beside
    /// missing or partial JSONL. A blocked writer stays with this bundle and its
    /// artifact is withheld from normal distributed shipping.
    pub(crate) async fn finalize_media_metrics(&mut self) -> Result<Option<MediaMetricsSummary>> {
        let result = self
            .finalize_media_metrics_with_idle_timeout(MEDIA_DRAIN_IDLE_TIMEOUT)
            .await;
        #[cfg(feature = "distributed")]
        if result.is_err() {
            // Failed finalization must not release the ordinary complete-artifact
            // channel. The local partial file remains available for diagnosis,
            // but neither partition nor upload can mistake it for a flushed run.
            self.media_records_path = None;
        }
        result
    }

    async fn finalize_media_metrics_with_idle_timeout(
        &mut self,
        idle_timeout: std::time::Duration,
    ) -> Result<Option<MediaMetricsSummary>> {
        let Some(handle) = self.media_handle.as_mut() else {
            return Ok(None);
        };
        // Dropping the server releases the tracker's sender; the drain thread
        // then sees channel-close and flushes observed records. This does not
        // imply completed fetches from cancelled or excused work.
        // `shutdown_run_resources` later finds the server already taken.
        if let Some(mut content_server) = self.content_server.take()
            && let Err(error) = content_server.shutdown().await
        {
            tracing::warn!(error = %error, "content server shutdown during media finalize failed");
        }
        // Drop this process's own handle on the record lane before waiting for
        // the aggregator. Aborted connections can deliver terminal records after
        // `shutdown()` returns, so channel closure is not covered by the
        // server's drain bound.
        drop(self.media_record_sender.take());

        let idle = tokio::time::sleep(idle_timeout);
        tokio::pin!(idle);
        let mut progress_open = true;
        let mut idle_enabled = true;
        let completion = loop {
            tokio::select! {
                biased;
                result = &mut handle.completion => break result,
                progress = handle.progress.changed(), if progress_open => {
                    match progress {
                        Ok(()) => match *handle.progress.borrow_and_update() {
                            Some(MediaDrainProgress::RecordIngested) => {
                                idle.as_mut().reset(
                                    tokio::time::Instant::now() + idle_timeout,
                                );
                            }
                            Some(MediaDrainProgress::Closing) => {
                                idle_enabled = false;
                            }
                            Some(MediaDrainProgress::ArtifactFlushed) => {
                                idle_enabled = false;
                                progress_open = false;
                            }
                            None => {}
                        }
                        Err(_) => progress_open = false,
                    }
                }
                _ = &mut idle, if idle_enabled => {
                    tracing::warn!(
                        idle_timeout = ?idle_timeout,
                        "media-record drain stopped making progress; failing the run because per-fetch evidence may be partial"
                    );
                    return Err(anyhow!(
                        "media-record drain made no progress for {idle_timeout:?}; per-fetch evidence may be partial, so the run cannot report success"
                    ));
                }
            }
        };

        match completion {
            Ok(result) => {
                // The completion message is sent only after the last write and
                // flush. Joining now cannot wait on a blocked filesystem call.
                self.media_handle
                    .take()
                    .context("completed media drain lost its handle")?
                    .join()?;
                let summary = result?;
                tracing::info!(
                    total_fetches = summary.total_fetches,
                    completed_fetches = summary.completed_fetches,
                    incomplete_fetches = summary.incomplete_fetches,
                    unmatched = summary.unmatched,
                    negative_ttmf = summary.negative_ttmf,
                    "media-fetch metrics finalized"
                );
                Ok(Some(summary))
            }
            Err(_) => {
                // A disconnected completion channel means the writer exited
                // without reporting. Its thread can be joined without blocking;
                // preserve its panic as the primary error when that is why.
                self.media_handle
                    .take()
                    .context("disconnected media drain lost its handle")?
                    .join()?;
                Err(anyhow!(
                    "media-record drain exited without reporting a result; per-fetch evidence is incomplete"
                ))
            }
        }
    }

    pub(crate) fn live_sink(&self) -> Option<Rc<dyn LiveResultsSink>> {
        let mut sinks: Vec<Rc<dyn LiveResultsSink>> = Vec::new();
        #[cfg(feature = "otel")]
        if let Some(native_otel) = self.native_otel.as_ref() {
            sinks.push(native_otel.sink());
        }
        #[cfg(feature = "mlflow")]
        if let Some(native_mlflow) = self.native_mlflow.as_ref() {
            sinks.push(native_mlflow.sink());
        }
        #[cfg(feature = "mlflow")]
        {
            match sinks.len() {
                0 => None,
                1 => sinks.pop(),
                _ => Some(Rc::new(
                    crate::capture::execute::mlflow_stream::FanoutLiveResultsSink::new(sinks),
                )),
            }
        }
        #[cfg(not(feature = "mlflow"))]
        {
            sinks.pop()
        }
    }

    pub(crate) async fn activate_live_streaming(&mut self) {
        #[cfg(feature = "otel")]
        if let Some(native_otel) = self.native_otel.as_ref() {
            native_otel.activate();
        }
        #[cfg(feature = "mlflow")]
        if let Some(native_mlflow) = self.native_mlflow.as_ref() {
            native_mlflow.activate().await;
        }
    }

    pub(crate) fn force_seal_live_streaming(&self) {
        #[cfg(feature = "otel")]
        if let Some(native_otel) = self.native_otel.as_ref() {
            native_otel.force_seal();
        }
        #[cfg(feature = "mlflow")]
        if let Some(native_mlflow) = self.native_mlflow.as_ref() {
            native_mlflow.force_seal();
        }
    }

    pub(crate) async fn release_live_streaming_after_report_commit(&self) {
        #[cfg(feature = "otel")]
        if let Some(native_otel) = self.native_otel.as_ref() {
            native_otel.release_after_report_commit().await;
        }
        #[cfg(feature = "mlflow")]
        if let Some(native_mlflow) = self.native_mlflow.as_ref() {
            native_mlflow.release_after_report_commit().await;
        }
    }

    pub(crate) fn activate_telemetry_streaming(&self, artifact_dir: &Path) -> Result<()> {
        if let Some(run) = &self.server_metrics {
            run.activate_storage(artifact_dir)?;
        }
        if let (Some(run), Some(path)) = (&self.gpu_telemetry, &self.gpu_records_path) {
            run.activate_jsonl_stream(path);
        }
        if let (Some(run), Some(path)) = (&self.network_latency, &self.network_latency_records_path)
        {
            run.activate_jsonl_stream(path);
        }
        if let Some(run) = &self.server_metrics {
            // The private transport exists only for a distributed controller.
            // Single-process runs retain their requested public artifact set.
            if self.stream_server_metrics_history
                && aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_some()
            {
                run.activate_jsonl_stream(&self.server_metrics_history_path);
            }
            if let Some(path) = &self.server_metrics_jsonl_path {
                run.activate_public_jsonl_stream(path);
            }
        }
        Ok(())
    }

    pub(crate) async fn finish_telemetry_streaming(&self) {
        if let Some(run) = &self.gpu_telemetry {
            run.finish_jsonl_stream().await;
        }
        if let Some(run) = &self.network_latency {
            run.finish_jsonl_stream().await;
        }
        if let Some(run) = &self.server_metrics {
            run.finish_jsonl_stream().await;
        }
    }

    #[cfg(feature = "distributed")]
    pub(crate) fn telemetry_artifact_relatives(&self, artifact_dir: &Path) -> Result<Vec<PathBuf>> {
        [
            self.gpu_records_path.as_ref(),
            self.network_latency_records_path.as_ref(),
            self.server_metrics_jsonl_path.as_ref(),
            self.server_metrics_parquet_wire_path.as_ref(),
            self.stream_server_metrics_history
                .then_some(&self.server_metrics_history_path),
        ]
        .into_iter()
        .flatten()
        .map(|path| {
            path.strip_prefix(artifact_dir)
                .map(Path::to_path_buf)
                .with_context(|| {
                    format!(
                        "telemetry artifact {} is outside artifact root {}",
                        path.display(),
                        artifact_dir.display()
                    )
                })
        })
        .collect()
    }

    /// The artifact-root-relative media records path when this process wired
    /// the media writer (the primary worker group with a serving root), for
    /// the distributed ship list. Derived from the path the writer streams to,
    /// so the shipped relative and the written file can never drift apart.
    /// `None` on nonprimary groups and whenever media stays inline.
    #[cfg(feature = "distributed")]
    pub(crate) fn media_records_artifact_relative(
        &self,
        artifact_dir: &Path,
    ) -> Result<Option<PathBuf>> {
        self.media_records_path
            .as_ref()
            .map(|path| {
                path.strip_prefix(artifact_dir)
                    .map(Path::to_path_buf)
                    .with_context(|| {
                        format!(
                            "media records artifact {} is outside artifact root {}",
                            path.display(),
                            artifact_dir.display()
                        )
                    })
            })
            .transpose()
    }

    pub(crate) async fn shutdown_run_resources(&mut self) {
        if let Some(checkpoint) = self.request_checkpoint.take()
            && let Err(error) = checkpoint.finish().await
        {
            tracing::warn!(
                error = %error,
                "request checkpoint closed incomplete during run shutdown; canonical final export continues"
            );
        }
        if let Some(profiler) = self.server_profiler.take()
            && let Err(error) = profiler.force_stop().await
        {
            tracing::warn!(
                error = %error,
                "server profiler failed to stop during run shutdown"
            );
        }
        #[cfg(feature = "otel")]
        if let Some(native_otel) = self.native_otel.take() {
            native_otel.abort().await;
        }
        #[cfg(feature = "mlflow")]
        if let Some(native_mlflow) = self.native_mlflow.take() {
            native_mlflow.abort().await;
        }
        // Server-metrics tasks belong to phase sidecars and have already
        // drained. Drop that retained source graph before supervised GPU
        // workers, matching the explicit run-owned cleanup order.
        if let Some(server_metrics) = self.server_metrics.take() {
            server_metrics.finish_jsonl_stream().await;
        }
        if let Some(gpu_telemetry) = self.gpu_telemetry.take() {
            gpu_telemetry.shutdown().await;
        }
        if let Some(network_latency) = self.network_latency.take() {
            network_latency.finish_jsonl_stream().await;
        }
        if let Some(mut content_server) = self.content_server.take()
            && let Err(error) = content_server.shutdown().await
        {
            tracing::warn!(
                error = format!("{error:#}"),
                "content server failed to shut down cleanly"
            );
        }
        // Early failure/cancellation has the same drain ownership as a normal
        // finalize: release our sender and join the writer so every completed
        // GET reaches disk. Dropping a JoinHandle would detach the task and can
        // leave an empty artifact even though the server observed transfers.
        drop(self.media_record_sender.take());
        match self.finalize_media_metrics().await {
            Ok(Some(summary)) => {
                tracing::info!(
                    total_fetches = summary.total_fetches,
                    unmatched = summary.unmatched,
                    "completed media records saved during run shutdown"
                );
            }
            Ok(None) => {}
            Err(error) => {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "media-record drain failed during run shutdown"
                );
            }
        }
    }
}

/// Resolve the run's artifact directory at the engine's execute entry, before
/// any preparation or sidecar work: lexically absolutize it against the
/// process working directory (`std::path::absolute` performs no filesystem
/// access, so `..` and symlink components survive untouched) and create it
/// eagerly, failing closed. The authored path is left in place when either
/// step fails — the assignment happens only after both succeed.
///
/// Policy: plan-time resolution stays side-effect-free (no mkdir, no canonicalize);
/// the engine that writes the artifacts owns absolutization and creation,
/// which keeps Kubernetes resolution pod-local. `create_run_artifacts` still
/// writes the phase manifests and user files; its own `create_dir_all` is a
/// no-op after this eager creation.
pub(crate) fn prepare_execute_entry_artifact_dir(artifact_dir: &mut PathBuf) -> Result<()> {
    let absolute = std::path::absolute(artifact_dir.as_path()).with_context(|| {
        format!(
            "resolving run artifact directory {} against the process working directory",
            artifact_dir.display()
        )
    })?;
    std::fs::create_dir_all(&absolute).with_context(|| {
        format!(
            "creating run artifact directory {} at execute entry",
            absolute.display()
        )
    })?;
    *artifact_dir = absolute;
    Ok(())
}

/// Create the run artifact directory and its setup-time files. `write_manifest`
/// gates the scheduled identity phase-manifest pre-pass. Graph and request-replay
/// entries disable setup placeholders; local graph execution writes its final
/// phase bundle separately when multiple concrete phases actually started.
pub(crate) fn create_run_artifacts(run: &NativeWorkloadPlan, write_manifest: bool) -> Result<()> {
    std::fs::create_dir_all(&run.artifact_dir).with_context(|| {
        format!(
            "creating run artifact directory {}",
            run.artifact_dir.display()
        )
    })?;
    if write_manifest {
        crate::kernel::phase_manifest::write_phase_manifest(
            &run.artifact_dir,
            &run.phases,
            &run.authored_phase_indices,
        )?;
    }
    crate::kernel::phase_manifest::write_adaptive_scale_manifest(
        &run.artifact_dir,
        &run.phases,
        &run.authored_phase_indices,
    )?;
    materialize_user_files(&run.artifact_dir, &run.user_files)
}

/// An artifact path as the oracle's log lines print it: absolute, without
/// resolving symlinks (`Path.resolve()` on an already absolute artifact
/// directory).
pub(crate) fn oracle_display_path(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;

    struct RemoveDirOnDrop(PathBuf);

    impl Drop for RemoveDirOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn execute_entry_artifact_dir_creates_absolute_paths_without_rewriting() {
        let anchor = tempfile::tempdir().expect("artifact anchor");
        let authored = anchor.path().join("nested").join("artifacts");
        let mut dir = authored.clone();
        prepare_execute_entry_artifact_dir(&mut dir).expect("create absolute artifact dir");
        assert_eq!(dir, authored, "absolute paths keep their spelling");
        assert!(dir.is_dir(), "execute entry creates the directory eagerly");
    }

    #[test]
    fn execute_entry_artifact_dir_absolutizes_relative_paths() {
        // The default `artifacts` root is authored relative; the engine must
        // pin it against its own working directory. The probe lives under the
        // crate-local `target/` (gitignored) and is removed on every exit.
        let relative = Path::new("target").join(format!("sidecar-entry-{}", std::process::id()));
        let expected = std::env::current_dir()
            .expect("process working directory")
            .join(&relative);
        let _cleanup = RemoveDirOnDrop(expected.clone());
        let mut dir = relative;
        prepare_execute_entry_artifact_dir(&mut dir).expect("create relative artifact dir");
        assert_eq!(
            dir, expected,
            "relative paths absolutize against the engine's working directory"
        );
        assert!(dir.is_dir(), "execute entry creates the directory eagerly");
    }

    #[test]
    fn execute_entry_artifact_dir_fails_closed_without_partial_mutation() {
        let anchor = tempfile::tempdir().expect("artifact anchor");
        let blocker = anchor.path().join("blocker");
        std::fs::write(&blocker, "a regular file, not a directory").expect("write blocker");
        let authored = blocker.join("artifacts");
        let mut dir = authored.clone();
        let error = prepare_execute_entry_artifact_dir(&mut dir)
            .expect_err("creation under a regular file must fail closed");
        let message = format!("{error:#}");
        assert!(
            message.contains("run artifact directory"),
            "error must name the artifact directory: {message}"
        );
        assert_eq!(dir, authored, "failure leaves the authored path untouched");
    }

    /// A served content record whose query string carries a parseable media tag
    /// (`rid`/`mi`/`td`), so the aggregator joins it into a `MediaRecord`.
    fn tagged_record() -> ContentRequestRecord {
        serde_json::from_value(serde_json::json!({
            "timestamp_ns": 1_300u64,
            "method": "GET",
            "path": "/content/images/x.png",
            "query_string": "rid=A&mi=0&td=1000",
            "status_code": 200,
            "body_bytes": 128u64,
            "latency_ns": 40u64,
        }))
        .unwrap()
    }

    /// A served content record with no media tag; the aggregator counts it as
    /// unmatched and yields no `MediaRecord`, so no artifact row is written.
    fn untagged_record() -> ContentRequestRecord {
        serde_json::from_value(serde_json::json!({
            "timestamp_ns": 9_999u64,
            "method": "GET",
            "path": "/content/images/y.png",
            "query_string": "garbage=1",
            "status_code": 200,
            "body_bytes": 16u64,
            "latency_ns": 10u64,
        }))
        .unwrap()
    }

    #[test]
    fn ingest_media_record_writes_only_matched_records() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(MEDIA_RECORDS_FILENAME);
        let mut aggregator = MediaFetchAggregator::new(true);
        let mut writer = MediaRecordWriter::create(&path).unwrap();

        // An untagged record is ingested (counted unmatched) but must not emit a
        // JSONL row; a tagged record both counts and writes exactly one row.
        ingest_media_record(&mut aggregator, Some(&mut writer), &untagged_record()).unwrap();
        ingest_media_record(&mut aggregator, Some(&mut writer), &tagged_record()).unwrap();
        writer.flush().unwrap();

        let lines = std::fs::read_to_string(&path).unwrap();
        assert_eq!(
            lines.lines().count(),
            1,
            "only the tag-matched fetch writes a media_records row"
        );
        let summary = aggregator.finish();
        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.unmatched, 1);
    }

    #[test]
    fn ingest_media_record_without_writer_still_aggregates() {
        // A run that publishes files but requests no media_records artifact still
        // folds fetch metrics: ingestion always happens, only the row write is
        // gated on a present writer.
        let mut aggregator = MediaFetchAggregator::new(true);
        ingest_media_record(&mut aggregator, None, &tagged_record()).unwrap();
        ingest_media_record(&mut aggregator, None, &tagged_record()).unwrap();
        let summary = aggregator.finish();
        assert_eq!(summary.total_fetches, 2);
        assert_eq!(
            summary
                .distributions
                .time_to_media_fetch
                .as_ref()
                .unwrap()
                .count,
            2
        );
        assert_eq!(
            summary
                .distributions
                .media_fetch_count
                .as_ref()
                .unwrap()
                .sum
                .as_f64(),
            Some(2.0)
        );
    }

    fn empty_resources() -> PreparedNativeSidecarResources {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        PreparedNativeSidecarResources {
            results_root: None,
            output_worker: None,
            shard_artifacts: Default::default(),
            real_clock_anchor: RealClockAnchor::now(),
            run_utc_anchor: None,
            clock,
            content_server: None,
            gpu_telemetry: None,
            network_latency: None,
            server_metrics: None,
            request_checkpoint: None,
            server_profiler: None,
            #[cfg(feature = "otel")]
            native_otel: None,
            #[cfg(feature = "mlflow")]
            native_mlflow: None,
            gpu_records_path: None,
            network_latency_records_path: None,
            server_metrics_jsonl_path: None,
            server_metrics_history_path: PathBuf::new(),
            stream_server_metrics_history: false,
            server_metrics_parquet_wire_path: None,
            media_handle: None,
            media_record_sender: None,
            #[cfg(feature = "distributed")]
            media_records_path: None,
        }
    }

    #[tokio::test]
    async fn empty_resources_finalize_media_metrics_is_none_and_idempotent() {
        let mut resources = empty_resources();
        // No media wiring: finalize reports no drain and is safe to call more
        // than once (the handle is taken on the first call).
        assert!(resources.finalize_media_metrics().await.unwrap().is_none());
        assert!(resources.finalize_media_metrics().await.unwrap().is_none());
        assert!(resources.live_sink().is_none());
    }

    #[test]
    fn per_record_artifact_requested_covers_each_independently_selectable_path() {
        use aiperf_core::protocol::protocol_dto::ArtifactSpec;

        assert!(
            !per_record_artifact_requested(&ArtifactSpec::default()),
            "no per-record artifact means no run-origin UTC mapping is needed"
        );
        // `raw_path` is independently selectable: a raw-only run still needs
        // the real-clock epoch mapping for its JSONL rows.
        for spec in [
            ArtifactSpec {
                records_path: Some("records.jsonl".into()),
                ..ArtifactSpec::default()
            },
            ArtifactSpec {
                records_parquet_path: Some("records.parquet".into()),
                ..ArtifactSpec::default()
            },
            ArtifactSpec {
                raw_path: Some("raw.jsonl".into()),
                ..ArtifactSpec::default()
            },
        ] {
            assert!(
                per_record_artifact_requested(&spec),
                "each per-record artifact path independently requests the mapping: {spec:?}"
            );
        }
    }

    #[tokio::test]
    async fn media_drain_thread_failure_fails_finalization() {
        let mut resources = empty_resources();
        resources.media_handle = Some(
            MediaDrainHandle::spawn(|_| -> Result<MediaMetricsSummary> {
                panic!("drain thread failure")
            })
            .unwrap(),
        );
        let error = resources
            .finalize_media_metrics()
            .await
            .expect_err("a failed drain must fail rather than publish synthetic evidence");
        assert!(
            format!("{error:#}").contains("drain thread panicked"),
            "unexpected error: {error:#}"
        );
        assert!(
            resources.media_handle.is_none(),
            "a panicked thread has exited and is reaped before the error returns"
        );
    }

    /// A content server whose shutdown always reports the drain bound expired.
    #[derive(Debug)]
    struct TimeoutShutdownServer;

    #[async_trait::async_trait]
    impl crate::content_server::ContentServerRuntime for TimeoutShutdownServer {
        fn status(&self) -> crate::content_server::ContentServerStatus {
            crate::content_server::ContentServerStatus {
                enabled: false,
                base_url: String::new(),
                content_dir: PathBuf::new(),
                reason: None,
            }
        }

        fn local_addr(&self) -> std::net::SocketAddr {
            "127.0.0.1:0".parse().unwrap()
        }

        fn request_snapshot(&self) -> crate::content_server::RequestTrackerSnapshot {
            crate::content_server::RequestTrackerSnapshot::default()
        }

        async fn shutdown(&mut self) -> crate::content_server::Result<()> {
            Err(crate::content_server::ContentServerError::ShutdownTimeout {
                timeout: std::time::Duration::from_secs(5),
            })
        }
    }

    #[tokio::test]
    async fn content_server_shutdown_timeout_degrades_and_does_not_fail_finalization() {
        // Finalization logs the degraded shutdown and continues: a timed-out
        // content server must not fail the run or drop observed media evidence.
        let (sender, receiver) = media_record_lane();
        let mut resources = empty_resources();
        resources.media_record_sender = Some(sender.clone());
        let dir = tempfile::tempdir().unwrap();
        let records_path = dir.path().join(MEDIA_RECORDS_FILENAME);
        resources.media_handle =
            Some(spawn_media_drain(records_path.clone(), receiver, true).unwrap());
        resources.content_server = Some(Box::new(TimeoutShutdownServer));
        // A record observed before the degraded shutdown must still reach the
        // committed evidence; asserting only that a summary exists would pass
        // even if the drain dropped every record.
        sender.send(tagged_record()).unwrap();
        // Release this test's own handle on the lane: finalization closes the
        // remaining sender, and a retained clone would leave the drain waiting
        // on a channel that can never close.
        drop(sender);

        let summary = resources
            .finalize_media_metrics()
            .await
            .expect("a content-server shutdown timeout is degraded, never fatal")
            .expect("observed media evidence survives a degraded server shutdown");
        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.completed_fetches, 1);
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&records_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1, "the observed fetch keeps its artifact row");
        assert!(rows[0]["completed"].as_bool().unwrap());
    }

    /// Open a loopback connection with a small receive buffer so a large
    /// response cannot fit in kernel buffers and the transfer stays active.
    async fn connect_with_small_receive_buffer(
        address: std::net::SocketAddr,
    ) -> tokio::net::TcpStream {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4096).unwrap();
        socket.connect(address).await.unwrap()
    }

    /// Read the response head and stop, leaving the body unread so the response
    /// stays in flight.
    async fn read_response_head(stream: &mut tokio::net::TcpStream) -> usize {
        use tokio::io::AsyncReadExt;

        let mut response_head = Vec::new();
        let mut chunk = [0_u8; 4096];
        while !response_head.windows(4).any(|window| window == b"\r\n\r\n") {
            let read = stream.read(&mut chunk).await.unwrap();
            assert!(read > 0, "server closed before writing response headers");
            response_head.extend_from_slice(&chunk[..read]);
            assert!(
                response_head.len() <= 64 * 1024,
                "response headers grew unbounded"
            );
        }
        assert!(response_head.starts_with(b"HTTP/1.1 200 OK"));
        let header_end = response_head
            .windows(4)
            .position(|window| window == b"\r\n\r\n")
            .unwrap()
            + 4;
        response_head.len() - header_end
    }

    /// Start the production content server wired to the production media lane,
    /// returning the bundle finalization drives plus the server's address.
    async fn production_media_bundle(
        content_dir: &Path,
        records_path: &Path,
    ) -> (PreparedNativeSidecarResources, std::net::SocketAddr) {
        let (sender, receiver) = media_record_lane();
        let mut resources = empty_resources();
        resources.media_record_sender = Some(sender.clone());
        resources.media_handle =
            Some(spawn_media_drain(records_path.to_path_buf(), receiver, true).unwrap());
        let server = NativeContentServerFactory::default()
            .start(ContentServerConfig {
                host: "127.0.0.1".into(),
                port: 0,
                content_dir: Some(content_dir.to_path_buf()),
                max_tracked_records: 8,
                record_sink: Some(sender),
            })
            .await
            .expect("production content server starts");
        let address = server.local_addr();
        resources.content_server = Some(server);
        (resources, address)
    }

    /// A live stalled fetch driven through the *production* drain and
    /// finalization: the content server's shutdown bound expires, the aborted
    /// transfer's terminal record reaches the production aggregator, and the
    /// committed artifacts carry it as an incomplete fetch with no
    /// completed-fetch sample.
    ///
    /// This is the coverage the retired test-local drain could not provide: it
    /// exercises server ownership, sender closure, the bounded join, the
    /// aggregator fold, the artifact write, and the report mapping as one path.
    #[tokio::test]
    async fn stalled_reader_through_production_finalization_commits_incomplete_evidence() {
        use tokio::io::AsyncWriteExt;

        const FILE_BYTES: usize = 16 * 1024 * 1024;
        let content_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            content_dir.path().join("stalled.bin"),
            vec![0x5a; FILE_BYTES],
        )
        .unwrap();
        let records_dir = tempfile::tempdir().unwrap();
        let records_path = records_dir.path().join(MEDIA_RECORDS_FILENAME);
        let (mut resources, address) =
            production_media_bundle(content_dir.path(), &records_path).await;

        let mut stream = connect_with_small_receive_buffer(address).await;
        stream
            .write_all(
                b"GET /content/stalled.bin?rid=run-1&mi=0&td=1000 HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
            )
            .await
            .unwrap();
        let _ = read_response_head(&mut stream).await;

        // Production finalization owns the server, its shutdown, the sender
        // closure, and the bounded drain join.
        let summary = resources
            .finalize_media_metrics()
            .await
            .expect("a degraded content-server shutdown is never fatal")
            .expect("the drain still finalizes observed evidence");

        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.completed_fetches, 0);
        assert_eq!(summary.incomplete_fetches, 1);
        let distributions = summary.distributions.clone();
        assert!(
            distributions.clone().into_metrics().is_empty(),
            "an aborted transfer contributes no completed-fetch distribution sample"
        );

        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&records_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1, "the aborted transfer must persist its row");
        let row = &rows[0];
        assert_eq!(row["rid"], "run-1");
        assert!(!row["completed"].as_bool().unwrap());
        assert!(
            row["error"]
                .as_str()
                .is_some_and(|error| error.contains("dropped before completion")),
            "the row must name the terminal failure: {row}"
        );
        assert_eq!(row["expected_body_bytes"], FILE_BYTES as u64);
        assert!(
            row["bytes"].as_u64().unwrap() < FILE_BYTES as u64,
            "an aborted transfer records its actual partial bytes: {row}"
        );

        // The committed report carries the same accounting, and the population
        // validation accepts it: completed + incomplete == total, and the
        // distributions report exactly the completed population.
        let counters = MediaFetchCounters {
            total_fetches: summary.total_fetches,
            completed_fetches: summary.completed_fetches,
            incomplete_fetches: summary.incomplete_fetches,
            unmatched: summary.unmatched,
            negative_ttmf: summary.negative_ttmf,
        };
        distributions
            .validate_counters(&counters)
            .expect("incomplete accounting is population-consistent");
        let outcome = RunOutcome {
            media_counters: Some(counters),
            media_metrics: distributions.into_metrics(),
            ..RunOutcome::default()
        };
        let report = NativeReport::from_outcome(&MetricsAccumulator::new().summarize(), &outcome);
        let serialized = serde_json::to_value(&report).unwrap();
        assert_eq!(
            serialized["media_counters"],
            serde_json::json!({
                "total_fetches": 1,
                "completed_fetches": 0,
                "incomplete_fetches": 1,
                "unmatched": 0,
                "negative_ttmf": 0,
            })
        );
        assert!(
            serialized.get("media_metrics").is_none(),
            "an all-incomplete run commits no completed-fetch distributions: {serialized}"
        );
        drop(stream);
    }

    /// HTTP/2 response streams run in hyper tasks outside the connection
    /// JoinSet. Holding a response body unread must still let connection
    /// teardown release the server-side tracked body and commit its terminal
    /// record through the same production finalization path as HTTP/1.
    #[tokio::test]
    async fn stalled_http2_reader_through_production_finalization_commits_incomplete_evidence() {
        const FILE_BYTES: usize = 16 * 1024 * 1024;
        let content_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            content_dir.path().join("stalled-h2.bin"),
            vec![0x68; FILE_BYTES],
        )
        .unwrap();
        let records_dir = tempfile::tempdir().unwrap();
        let records_path = records_dir.path().join(MEDIA_RECORDS_FILENAME);
        let (mut resources, address) =
            production_media_bundle(content_dir.path(), &records_path).await;

        let stream = connect_with_small_receive_buffer(address).await;
        let (mut sender, connection) = hyper::client::conn::http2::handshake(
            hyper_util::rt::TokioExecutor::new(),
            hyper_util::rt::TokioIo::new(stream),
        )
        .await
        .unwrap();
        let client_connection = tokio::spawn(connection);
        let response = sender
            .send_request(
                axum::http::Request::get(format!(
                    "http://{address}/content/stalled-h2.bin?rid=stall-h2&mi=0&td=1000"
                ))
                .body(axum::body::Body::empty())
                .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::OK);
        let response_body = response.into_body();

        let summary = resources
            .finalize_media_metrics()
            .await
            .expect("a stalled HTTP/2 fetch degrades shutdown, not finalization")
            .expect("HTTP/2 teardown closes the media lane and drains the row");
        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.completed_fetches, 0);
        assert_eq!(summary.incomplete_fetches, 1);
        assert!(summary.distributions.into_metrics().is_empty());

        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&records_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["rid"], "stall-h2");
        assert!(!rows[0]["completed"].as_bool().unwrap());
        assert_eq!(rows[0]["expected_body_bytes"], FILE_BYTES as u64);
        assert!(rows[0]["bytes"].as_u64().unwrap() < FILE_BYTES as u64);
        assert!(
            rows[0]["error"]
                .as_str()
                .is_some_and(|error| error.contains("dropped before completion")),
            "the HTTP/2 row names its terminal failure: {}",
            rows[0]
        );

        drop(response_body);
        drop(sender);
        client_connection.abort();
        let _ = client_connection.await;
    }

    /// The control for the stalled case: a fully drained client through the same
    /// production drain and finalization records a completed fetch and its
    /// distribution sample.
    #[tokio::test]
    async fn healthy_reader_through_production_finalization_records_a_complete_fetch() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        const FILE_BYTES: usize = 256 * 1024;
        let content_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            content_dir.path().join("healthy.bin"),
            vec![0x33; FILE_BYTES],
        )
        .unwrap();
        let records_dir = tempfile::tempdir().unwrap();
        let records_path = records_dir.path().join(MEDIA_RECORDS_FILENAME);
        let (mut resources, address) =
            production_media_bundle(content_dir.path(), &records_path).await;

        let mut stream = connect_with_small_receive_buffer(address).await;
        stream
            .write_all(
                b"GET /content/healthy.bin?rid=run-2&mi=0&td=1000 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        assert!(
            response.ends_with(&[0x33; 16]),
            "the healthy client must receive the whole body"
        );

        let summary = resources
            .finalize_media_metrics()
            .await
            .expect("a healthy drain must not report a degraded shutdown")
            .expect("the drain finalizes its observed evidence");
        assert_eq!(summary.total_fetches, 1);
        assert_eq!(summary.completed_fetches, 1);
        assert_eq!(summary.incomplete_fetches, 0);
        assert_eq!(
            summary
                .distributions
                .time_to_media_fetch
                .as_ref()
                .map(|stats| stats.count),
            Some(1),
            "a completed fetch feeds the distribution"
        );

        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&records_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1);
        assert!(rows[0]["completed"].as_bool().unwrap());
        assert!(rows[0].get("error").is_none(), "{}", rows[0]);
        assert_eq!(rows[0]["bytes"], FILE_BYTES as u64);
    }

    /// Every completed record restarts the idle bound, so a healthy drain whose
    /// total duration exceeds that bound must still succeed. Tokio time is
    /// paused and moves only through explicit `advance` calls, each issued after
    /// the real drain thread has reported the previous record: neither an OS
    /// scheduling delay nor wall-clock pacing can decide the verdict.
    #[tokio::test(start_paused = true)]
    async fn progressing_media_drain_outlasts_idle_bound_without_losing_evidence() {
        const RECORDS: usize = 6;
        const IDLE_BOUND: std::time::Duration = std::time::Duration::from_millis(100);
        // Each gap is well inside the bound, but three consecutive gaps exceed
        // it: only a per-record reset keeps this drain alive.
        const GAP: std::time::Duration = std::time::Duration::from_millis(40);

        let (sender, receiver) = media_record_lane();
        let directory = tempfile::tempdir().unwrap();
        let records_path = directory.path().join(MEDIA_RECORDS_FILENAME);
        let mut resources = empty_resources();
        let handle = spawn_media_drain(records_path.clone(), receiver, true).unwrap();
        // The test's own view of the drain thread's progress channel, so it can
        // wait for each record without touching the finalizer's receiver.
        let mut observed = handle.progress.clone();
        resources.media_handle = Some(handle);

        // A paused current-thread runtime auto-advances to the next timer
        // whenever it is idle, which would fire the idle bound while the real
        // drain thread is still writing. A running blocking-pool task inhibits
        // that auto-advance, so time moves only through `advance` below.
        let (release_clock, hold_clock) = std::sync::mpsc::channel::<()>();
        let clock_hold = tokio::task::spawn_blocking(move || {
            let _ = hold_clock.recv();
        });

        let started = tokio::time::Instant::now();
        let producer = async move {
            for _ in 0..RECORDS {
                sender.send(tagged_record()).unwrap();
                observed
                    .changed()
                    .await
                    .expect("the drain thread reports each ingested record");
                assert!(matches!(
                    *observed.borrow_and_update(),
                    Some(MediaDrainProgress::RecordIngested)
                ));
                tokio::time::advance(GAP).await;
            }
            // Releasing the last sender lets the drain flush and complete.
            drop(sender);
        };
        let (summary, ()) = tokio::join!(
            resources.finalize_media_metrics_with_idle_timeout(IDLE_BOUND),
            producer
        );
        let summary = summary
            .expect("progress, not total elapsed time, keeps a healthy drain alive")
            .expect("the completed drain returns its observations");
        assert!(
            started.elapsed() > IDLE_BOUND,
            "the drain must outlast its idle bound for this test to prove anything"
        );
        drop(release_clock);
        clock_hold.await.unwrap();
        assert_eq!(summary.total_fetches, RECORDS as u64);
        assert_eq!(summary.completed_fetches, RECORDS as u64);
        assert_eq!(summary.incomplete_fetches, 0);
        assert_eq!(
            summary
                .distributions
                .time_to_media_fetch
                .as_ref()
                .map(|stats| stats.count),
            Some(RECORDS)
        );
        let rows: Vec<serde_json::Value> = std::fs::read_to_string(&records_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), RECORDS, "every slow-drained row is flushed");
        assert!(rows.iter().all(|row| row["completed"] == true));
    }

    #[tokio::test]
    async fn slow_close_outlasts_idle_bound_without_failing() {
        let (closing_tx, closing_rx) = tokio::sync::oneshot::channel();
        let mut resources = empty_resources();
        resources.media_handle = Some(
            MediaDrainHandle::spawn(move |progress| {
                progress.send(Some(MediaDrainProgress::Closing)).unwrap();
                closing_tx.send(()).unwrap();
                let (_pacing_tx, pacing_rx) = std::sync::mpsc::channel::<()>();
                pacing_rx
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .unwrap_err();
                progress
                    .send(Some(MediaDrainProgress::ArtifactFlushed))
                    .unwrap();
                Ok(MediaMetricsSummary::default())
            })
            .unwrap(),
        );

        // Do not start finalization until Closing is visible. The subsequent
        // 50 ms close exceeds the 10 ms ingestion idle bound, and must still
        // succeed rather than racing the initial deadline.
        closing_rx.await.unwrap();
        let summary = resources
            .finalize_media_metrics_with_idle_timeout(std::time::Duration::from_millis(10))
            .await
            .expect("a healthy close is not an idle filesystem wait")
            .expect("the flushed drain returns its summary");
        assert_eq!(summary.total_fetches, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn media_drain_wait_is_bounded_and_retains_the_blocked_thread() {
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let mut resources = empty_resources();
        resources.media_handle = Some(
            MediaDrainHandle::spawn(move |_| {
                release_rx.recv().unwrap();
                Ok(MediaMetricsSummary::default())
            })
            .unwrap(),
        );

        let error = resources
            .finalize_media_metrics()
            .await
            .expect_err("an expired drain fails rather than publishing partial evidence");
        assert!(
            format!("{error:#}").contains("per-fetch evidence may be partial"),
            "unexpected error: {error:#}"
        );
        assert!(
            resources.media_handle.is_some(),
            "a timeout retains the blocked writer's ownership for cleanup or retry"
        );

        release_tx.send(()).unwrap();
        resources
            .media_handle
            .take()
            .unwrap()
            .join()
            .expect("the released writer joins");
        assert!(resources.finalize_media_metrics().await.unwrap().is_none());
    }

    #[cfg(unix)]
    #[tokio::test(start_paused = true)]
    async fn genuinely_blocked_media_writer_times_out_off_the_async_executor() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let directory = tempfile::tempdir().unwrap();
        let records_path = directory.path().join(MEDIA_RECORDS_FILENAME);
        let fifo = CString::new(records_path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `fifo` is a live NUL-terminated path and mkfifo only reads it.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);

        let (sender, receiver) = media_record_lane();
        let mut resources = empty_resources();
        resources.media_record_sender = Some(sender);
        #[cfg(feature = "distributed")]
        {
            resources.media_records_path = Some(records_path.clone());
        }
        resources.media_handle =
            Some(spawn_media_drain(records_path.clone(), receiver, true).unwrap());

        // A real filesystem open on a write-only FIFO blocks until a reader
        // arrives. The fallback release prevents a regression from hanging the
        // test binary if the writer ever moves back onto the async executor.
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_path = records_path.clone();
        let releaser = std::thread::spawn(move || {
            let _ = release_rx.recv_timeout(std::time::Duration::from_secs(10));
            let _reader = std::fs::File::open(release_path).unwrap();
        });
        tokio::task::yield_now().await;

        let error = resources
            .finalize_media_metrics()
            .await
            .expect_err("a genuinely blocked writer must fail finalization");
        assert!(
            format!("{error:#}").contains("per-fetch evidence may be partial"),
            "unexpected error: {error:#}"
        );
        #[cfg(feature = "distributed")]
        assert!(
            resources.media_records_path.is_none(),
            "a failed drain is withheld from the normal distributed ship list"
        );

        release_tx.send(()).unwrap();
        resources
            .media_handle
            .take()
            .unwrap()
            .join()
            .expect("the released FIFO writer joins");
        releaser.join().unwrap();
    }

    #[tokio::test]
    async fn media_drain_counts_reach_the_outcome_with_real_nonzero_counters() {
        // Real observed events through the production drain wiring: one normal
        // tagged fetch, one fetch tagged with a future dispatch time (clamped
        // to zero TTMF), and one untagged fetch excluded from the records.
        let (sender, record_rx) = media_record_lane();
        let mut resources = empty_resources();
        resources.media_record_sender = Some(sender);

        let dir = tempfile::tempdir().unwrap();
        let records_path = dir.path().join(MEDIA_RECORDS_FILENAME);
        let writer_path = records_path.clone();
        resources.media_handle = Some(spawn_media_drain(writer_path, record_rx, true).unwrap());

        let skewed = ContentRequestRecord {
            query_string: "rid=A&mi=1&td=9000".into(),
            timestamp_ns: 4_000,
            ..tagged_record()
        };
        {
            let sender = resources.media_record_sender.as_ref().unwrap();
            sender.send(tagged_record()).unwrap();
            sender.send(skewed).unwrap();
            sender.send(untagged_record()).unwrap();
        }

        let summary = resources
            .finalize_media_metrics()
            .await
            .unwrap()
            .expect("a completed drain returns its observed summary");
        assert_eq!(summary.total_fetches, 2);
        assert_eq!(summary.unmatched, 1);
        assert_eq!(summary.negative_ttmf, 1);

        let outcome = RunOutcome {
            media_counters: Some(MediaFetchCounters {
                total_fetches: summary.total_fetches,
                completed_fetches: summary.completed_fetches,
                incomplete_fetches: summary.incomplete_fetches,
                unmatched: summary.unmatched,
                negative_ttmf: summary.negative_ttmf,
            }),
            media_metrics: summary.distributions.into_metrics(),
            ..RunOutcome::default()
        };
        let report = NativeReport::from_outcome(&MetricsAccumulator::new().summarize(), &outcome);
        let serialized = serde_json::to_value(&report).unwrap();
        assert_eq!(
            serialized["media_counters"],
            serde_json::json!({
                "total_fetches": 2,
                "completed_fetches": 2,
                "incomplete_fetches": 0,
                "unmatched": 1,
                "negative_ttmf": 1,
            })
        );

        assert_eq!(
            serialized["media_metrics"]["time_to_media_fetch"]["series"][0]["stats"]["count"],
            2
        );
        assert_eq!(
            serialized["media_metrics"]["media_fetch_count"]["series"][0]["stats"]["sum"],
            2.0
        );

        // The raw artifact carries only the matched fetches, the skewed one
        // clamped to zero TTMF.
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&records_path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(lines.len(), 2, "only matched fetches write rows");
        assert_eq!(lines[0]["time_to_media_fetch_ns"], 300);
        assert_eq!(lines[1]["time_to_media_fetch_ns"], 0);
    }

    #[test]
    fn virtual_media_drain_validates_and_reaches_native_and_shard_outputs() {
        let (sender, record_rx) = media_record_lane();
        sender.send(tagged_record()).unwrap();
        drop(sender);
        let dir = tempfile::tempdir().unwrap();
        let records_path = dir.path().join(MEDIA_RECORDS_FILENAME);
        let (progress, _progress_rx) = tokio::sync::watch::channel(None);
        let summary = run_media_drain(records_path.clone(), record_rx, false, progress).unwrap();
        let counters = MediaFetchCounters {
            total_fetches: summary.total_fetches,
            completed_fetches: summary.completed_fetches,
            incomplete_fetches: summary.incomplete_fetches,
            unmatched: summary.unmatched,
            negative_ttmf: summary.negative_ttmf,
        };
        summary.distributions.validate_counters(&counters).unwrap();
        assert!(summary.distributions.time_to_media_fetch.is_none());
        assert_eq!(
            summary
                .distributions
                .media_serving_latency
                .as_ref()
                .unwrap()
                .count,
            1
        );

        let outcome = RunOutcome {
            media_counters: Some(counters),
            media_metrics: summary.distributions.clone().into_metrics(),
            ..RunOutcome::default()
        };
        let report = NativeReport::from_outcome(&MetricsAccumulator::new().summarize(), &outcome);
        let serialized = serde_json::to_value(&report).unwrap();
        assert!(
            serialized["media_metrics"]
                .get("time_to_media_fetch")
                .is_none()
        );
        assert_eq!(
            serialized["media_metrics"]["media_serving_latency"]["series"][0]["stats"]["count"],
            1
        );
        let row: serde_json::Value = serde_json::from_str(
            std::fs::read_to_string(&records_path)
                .unwrap()
                .lines()
                .next()
                .unwrap(),
        )
        .unwrap();
        assert!(row.get("time_to_media_fetch_ns").is_none());

        let shard = crate::distributed::shard::RecordsShardPartition::new(0, Vec::new())
            .with_media_counters(Some(counters))
            .with_media_distributions(Some(summary.distributions.clone()));
        let restored: crate::distributed::shard::RecordsShardPartition =
            rmp_serde::from_slice(&shard.to_bytes().unwrap()).unwrap();
        assert_eq!(restored.media_distributions(), Some(&summary.distributions));
    }

    #[test]
    fn media_drain_orders_rows_by_tag_key_regardless_of_arrival() {
        // Fetches complete concurrently, so arrival order is a scheduling
        // artifact. Two drains fed the same fetch set in different orders must
        // produce the same artifact bytes.
        fn drain(order: &[(&str, u32)]) -> Vec<u8> {
            let (sender, record_rx) = media_record_lane();
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(MEDIA_RECORDS_FILENAME);
            for (rid, mi) in order {
                sender
                    .send(ContentRequestRecord {
                        query_string: format!("rid={rid}&mi={mi}&td=1000"),
                        timestamp_ns: 1_300,
                        ..tagged_record()
                    })
                    .unwrap();
            }
            drop(sender);
            let (progress, _progress_rx) = tokio::sync::watch::channel(None);
            run_media_drain(path.clone(), record_rx, true, progress).expect("drain");
            std::fs::read(&path).unwrap()
        }

        let forward = drain(&[("b", 0), ("a", 1), ("a", 0)]);
        let reverse = drain(&[("a", 0), ("a", 1), ("b", 0)]);
        assert_eq!(
            forward, reverse,
            "the same fetch set must produce identical artifact bytes"
        );
        let keys: Vec<(String, u32)> = String::from_utf8(forward)
            .unwrap()
            .lines()
            .map(|line| {
                let row: serde_json::Value = serde_json::from_str(line).unwrap();
                (
                    row["rid"].as_str().unwrap().to_string(),
                    row["mi"].as_u64().unwrap() as u32,
                )
            })
            .collect();
        assert_eq!(
            keys,
            vec![
                ("a".to_string(), 0),
                ("a".to_string(), 1),
                ("b".to_string(), 0)
            ]
        );
    }

    #[test]
    fn duplicate_media_keys_have_total_order_through_bounded_external_merge() {
        let records: Vec<ContentRequestRecord> = (0..12)
            .map(|index| ContentRequestRecord {
                path: format!("/content/images/{:02}.png", 11 - index),
                query_string: "rid=duplicate&mi=0&td=1000".into(),
                timestamp_ns: 1_300 + index,
                status_code: if index % 2 == 0 { 200 } else { 206 },
                body_bytes: 100 + index,
                ..tagged_record()
            })
            .collect();
        let mut reverse = records.clone();
        reverse.reverse();

        fn drain(records: &[ContentRequestRecord]) -> (Vec<u8>, usize) {
            let (sender, record_rx) = media_record_lane();
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join(MEDIA_RECORDS_FILENAME);
            for record in records {
                sender.send(record.clone()).unwrap();
            }
            drop(sender);
            let (progress, _progress_rx) = tokio::sync::watch::channel(None);
            run_media_drain_with_spool_limits(path.clone(), record_rx, true, progress, 2, 3)
                .expect("bounded external merge");
            let bytes = std::fs::read(&path).unwrap();
            // Six initial chunks require multiple merge passes. Only the final
            // artifact remains after the spool TempDir is released.
            let remaining = std::fs::read_dir(dir.path()).unwrap().count();
            (bytes, remaining)
        }

        let (forward_bytes, forward_remaining) = drain(&records);
        let (reverse_bytes, reverse_remaining) = drain(&reverse);
        assert_eq!(forward_remaining, 1, "forward spool was not cleaned");
        assert_eq!(reverse_remaining, 1, "reverse spool was not cleaned");
        assert_eq!(
            forward_bytes, reverse_bytes,
            "duplicate keys must not preserve arrival order"
        );
        let actual: Vec<MediaRecord> = String::from_utf8(forward_bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let mut aggregator = MediaFetchAggregator::new(true);
        let mut expected: Vec<MediaRecord> = records
            .iter()
            .map(|record| aggregator.ingest(record).unwrap())
            .collect();
        expected.sort();
        assert_eq!(actual, expected);
    }

    /// The media lane accepts a large undrained burst and aggregates every
    /// record.
    ///
    /// This is the negative control for a bounded lane: one cannot even be
    /// built through
    /// [`media_record_lane`] (its record type is an unbounded sender), and a
    /// lane that silently dropped a record for want of room fails the count.
    #[test]
    fn media_record_lane_accepts_an_undrained_burst_beyond_the_retired_bound() {
        // Four times the retired 256-record capacity, plus one, with no drain
        // attached while the burst is produced.
        const BURST: u64 = 1025;
        let (sender, record_rx) = media_record_lane();
        for _ in 0..BURST {
            sender
                .send(tagged_record())
                .expect("an unbounded media lane never rejects a record");
        }

        let dir = tempfile::tempdir().unwrap();
        drop(sender);
        // The lane is closed and fully buffered, so this synchronous drain
        // cannot wait for a future producer.
        let (progress, progress_receiver) = tokio::sync::watch::channel(None);
        let summary = run_media_drain(
            dir.path().join(MEDIA_RECORDS_FILENAME),
            record_rx,
            true,
            progress,
        )
        .expect("the media artifact drains successfully");
        assert_eq!(
            summary.total_fetches, BURST,
            "every record the lane accepted reaches the aggregator"
        );
        let rows = std::fs::read_to_string(dir.path().join(MEDIA_RECORDS_FILENAME)).unwrap();
        assert_eq!(
            rows.lines().count(),
            BURST as usize,
            "every accepted record reaches the flushed JSONL artifact"
        );
        assert!(matches!(
            *progress_receiver.borrow(),
            Some(MediaDrainProgress::ArtifactFlushed)
        ));
    }

    #[tokio::test]
    async fn early_shutdown_joins_drain_and_saves_a_completed_real_get() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let content = tempfile::tempdir().unwrap();
        std::fs::create_dir(content.path().join("images")).unwrap();
        std::fs::write(content.path().join("images/test.png"), b"real-get-body").unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let records_path = artifacts.path().join(MEDIA_RECORDS_FILENAME);
        let (sender, record_rx) = media_record_lane();
        let mut resources = empty_resources();
        resources.media_record_sender = Some(sender.clone());
        resources.media_handle = Some(
            spawn_media_drain(records_path.clone(), record_rx, false)
                .expect("start early-shutdown media drain"),
        );
        resources.content_server = Some(
            NativeContentServerFactory::default()
                .start(ContentServerConfig {
                    host: "127.0.0.1".into(),
                    port: 0,
                    content_dir: Some(content.path().to_owned()),
                    max_tracked_records: 4,
                    record_sink: Some(sender),
                })
                .await
                .unwrap(),
        );
        let address = resources.content_server.as_ref().unwrap().local_addr();
        let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
        stream
            .write_all(
                b"GET /content/images/test.png?rid=early&mi=0&td=1000 HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        let mut response = Vec::new();
        stream.read_to_end(&mut response).await.unwrap();
        assert!(response.starts_with(b"HTTP/1.1 200 OK"));
        assert!(response.ends_with(b"real-get-body"));
        assert_eq!(
            resources
                .content_server
                .as_ref()
                .unwrap()
                .request_snapshot()
                .total_requests,
            1
        );

        // This is the failure/cancellation cleanup path, deliberately without
        // calling finalize_media_metrics first.
        resources.shutdown_run_resources().await;
        assert!(resources.content_server.is_none());
        assert!(resources.media_record_sender.is_none());
        assert!(resources.media_handle.is_none());
        let text = std::fs::read_to_string(&records_path).unwrap();
        let rows: Vec<MediaRecord> = text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1, "completed GET row was lost: {text}");
        assert_eq!(rows[0].rid, "early");
        assert_eq!(rows[0].bytes, 13);
        assert!(rows[0].time_to_media_fetch_ns.is_none());
        assert_eq!(
            std::fs::read_dir(artifacts.path()).unwrap().count(),
            1,
            "external-sort spool was not cleaned"
        );
    }

    #[tokio::test]
    async fn empty_resources_shutdown_is_a_noop() {
        // Shutting down a bundle that owns no live sidecars must not panic and must
        // leave every optional resource cleared.
        let mut resources = empty_resources();
        resources.shutdown_run_resources().await;
        assert!(resources.content_server.is_none());
        assert!(resources.gpu_telemetry.is_none());
        assert!(resources.network_latency.is_none());
        assert!(resources.server_metrics.is_none());
    }
}
