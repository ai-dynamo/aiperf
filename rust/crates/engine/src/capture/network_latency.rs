// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Profiling-bounded network RTT calibration for one native run.
//!
//! The scheduled phase supplies the start/end barriers. Interval probes are
//! fire-and-forget (the final barrier aborts whatever is still in flight),
//! after which each target is topped up toward the configured successful-sample
//! floor before the metrics accumulator is summarized. The top-up is best
//! effort: it stops at `complete_topup_timeout_ns` (shared across all targets)
//! or at twice the floor in trials per target, so a target can finish below
//! the floor.

pub mod accumulator;
pub mod model;
/// Clock-injected TCP-connect RTT calibration.
///
/// This resolves once, opens a fresh plain TCP connection for every sample,
/// retains failures without failing the benchmark, and computes one flat mean
/// over successful samples.
pub mod probe;

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::Path;
use std::rc::Rc;

use accumulator::{NetworkLatencyAccumulator, SuccessfulRttTotals};
use aiperf_core::clock::Clock;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use anyhow::{Context, Result, ensure};
use model::{NetworkLatencySample, NetworkLatencyTarget};
use probe::{NetworkLatencyProbe, TcpConnectProbe};
use tokio::sync::Notify;
use tokio::task::JoinHandle;
use {
    crate::kernel::telemetry_writer::FlushPolicy, crate::kernel::telemetry_writer::JsonlStream,
    crate::kernel::telemetry_writer::flush_and_sync_data,
    crate::kernel::telemetry_writer::open_truncated_writer,
};

#[cfg(unix)]
use aiperf_core::model::distributed::network_rtt::MAX_PROBE_HOST_BYTES;
use aiperf_core::model::distributed::network_rtt::ProbeRttSummary;
use {
    aiperf_core::model::distributed::ModuloWorkerGroupPartition,
    aiperf_core::model::distributed::WorkerGroupPartition,
};
use {
    aiperf_core::protocol::protocol_dto::NetworkLatencyProbeSpec,
    aiperf_core::protocol::protocol_dto::NetworkLatencySpec,
};

/// Name of the test-only per-worker-group RTT override.
///
/// @env type: string
/// @env default: null
/// @env description: TEST ONLY. Replaces the resolved network RTT of the listed worker groups, as comma-separated `worker_group_id=milliseconds` pairs (for example `0=0.1,1=10,2=25,3=40`). Applies only when network latency calibration is enabled (otherwise it is ignored with a warning); unlisted groups keep their fixed or measured RTT, and a single-process run is worker group 0. Ids are plain decimal digits and may appear once; each value must be finite and positive in both milliseconds and nanoseconds. The value is validated when the run starts, and any invalid entry fails the run before a request is sent. An applied override is logged as a warning because the run's network-adjusted metrics are no longer comparable to a measured run.
const TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV: &str = "AIPERF_TEST_NETWORK_RTT_MS_BY_WORKER_GROUP";

/// One worker group's resolved network RTT, ready to stamp its records.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkerGroupNetworkRtt {
    /// The worker group that measured the RTT (0 for a single-process run).
    pub worker_group_id: u32,
    /// The strictly positive RTT (ns), or `None` when calibration produced none.
    pub rtt_ns: Option<f64>,
    /// The successful probes behind `rtt_ns`, present only when it was
    /// measured by this process's probes (never for a fixed mean or a test
    /// override). A distributed controller pools groups sharing a host by it.
    pub probe_summary: Option<ProbeRttSummary>,
}

/// Resolve this worker group's RTT when network latency calibration is
/// configured. Must run after the probe sidecar finished, before capture.
///
/// A test override was validated when the run was built
/// ([`NetworkLatencyRun::new`]), so resolving cannot fail.
pub fn resolve_worker_group_network_rtt(
    network_latency: Option<&NetworkLatencyRun>,
) -> Option<WorkerGroupNetworkRtt> {
    let network_latency = network_latency?;
    let worker_group_id = network_latency.worker_group_id;
    let mut probe_summary = None;
    let rtt_ns = match network_latency.rtt_override_ns {
        Some(rtt_ns) => {
            tracing::warn!(
                worker_group_id,
                rtt_ms = rtt_ns / 1_000_000.0,
                env = TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV,
                "network RTT replaced by a test override; network-adjusted metrics are not \
                 comparable to a measured run"
            );
            Some(rtt_ns)
        }
        None => {
            let rtt_ns = network_latency.mean_rtt_ns();
            if network_latency.is_active_probe() && rtt_ns.is_none() {
                tracing::warn!(
                    worker_group_id,
                    "network latency calibration collected no successful probes; adjusted \
                     metrics are omitted"
                );
            }
            if rtt_ns.is_some() {
                probe_summary = network_latency
                    .probe_rtt_totals()
                    .and_then(|totals| probe_rtt_summary(totals, local_host_name()));
            }
            rtt_ns
        }
    };
    Some(WorkerGroupNetworkRtt {
        worker_group_id,
        rtt_ns,
        probe_summary,
    })
}

/// Pairs measured probe totals with the host that ran them. `None` without a
/// host name or when the totals cannot be pooled.
fn probe_rtt_summary(totals: SuccessfulRttTotals, host: Option<String>) -> Option<ProbeRttSummary> {
    let summary = ProbeRttSummary {
        host: host?,
        sum_ns: totals.sum_ns,
        count: totals.count,
    };
    summary.is_valid().then_some(summary)
}

/// This host's name, or `None` (logged at debug) when it cannot be read or is
/// not UTF-8. Without it the group's RTT is simply not pooled.
#[cfg(not(unix))]
fn local_host_name() -> Option<String> {
    tracing::debug!("host name is unavailable; this worker group's measured RTT is not pooled");
    None
}

/// This host's name, or `None` (logged at debug) when it cannot be read or is
/// not UTF-8. Without it the group's RTT is simply not pooled.
#[cfg(unix)]
fn local_host_name() -> Option<String> {
    let mut buffer = [0u8; MAX_PROBE_HOST_BYTES + 1];
    // SAFETY: `buffer` is valid for writes of `buffer.len()` bytes for the
    // duration of the call, and `gethostname` writes at most that many.
    let status = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) };
    if status != 0 {
        tracing::debug!(
            error = %std::io::Error::last_os_error(),
            "cannot read the host name; this worker group's measured RTT is not pooled by host"
        );
        return None;
    }
    // POSIX leaves truncation unterminated; a name without a NUL in the buffer
    // is treated as unreadable rather than guessed at.
    let Some(length) = buffer.iter().position(|byte| *byte == 0) else {
        tracing::debug!("host name is too long; this worker group's measured RTT is not pooled");
        return None;
    };
    match std::str::from_utf8(&buffer[..length]) {
        Ok(host) if !host.is_empty() => Some(host.to_string()),
        _ => {
            tracing::debug!(
                "host name is empty or not UTF-8; this worker group's measured RTT is not pooled"
            );
            None
        }
    }
}

/// Warn when the test override is set on a run whose network latency
/// calibration is disabled, where it has no effect.
pub fn warn_if_rtt_override_ignored() {
    if matches!(
        aiperf_core::env::read_raw(TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV),
        Ok(Some(_)) | Err(_)
    ) {
        tracing::warn!(
            env = TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV,
            "network RTT test override is set but network latency calibration is disabled; \
             it is ignored"
        );
    }
}

/// This process's worker group identity: `(id, count)`, `(0, 1)` when single-process.
fn worker_group_identity() -> (u32, u32) {
    ModuloWorkerGroupPartition::from_env()
        .map(|partition| (partition.worker_group_id(), partition.worker_group_count()))
        .unwrap_or((0, 1))
}

/// Read and validate the test override, returning this worker group's RTT (ns).
///
/// # Errors
///
/// Fails when the variable is set but not valid Unicode or malformed.
fn rtt_override_ns_from_env(worker_group_id: u32, worker_group_count: u32) -> Result<Option<f64>> {
    let Some(raw) = aiperf_core::env::read_raw(TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV)
        .map_err(|error| anyhow::anyhow!("{error}"))?
    else {
        return Ok(None);
    };
    let overrides = parse_rtt_overrides_ns(&raw)
        .with_context(|| format!("parsing {TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV}"))?;
    let unknown: Vec<u32> = overrides
        .keys()
        .copied()
        .filter(|id| *id >= worker_group_count)
        .collect();
    if !unknown.is_empty() {
        tracing::warn!(
            env = TEST_NETWORK_RTT_MS_BY_WORKER_GROUP_ENV,
            worker_group_count,
            unknown_worker_groups = ?unknown,
            "network RTT test override names worker groups this run does not have"
        );
    }
    Ok(overrides.get(&worker_group_id).copied())
}

/// Parse `id=ms[,id=ms...]` into RTTs in nanoseconds. Ids are plain decimal
/// digits and unique; every RTT must be finite and positive after the
/// millisecond-to-nanosecond conversion.
fn parse_rtt_overrides_ns(raw: &str) -> Result<BTreeMap<u32, f64>> {
    let mut overrides = BTreeMap::new();
    for entry in raw.split(',') {
        let entry = entry.trim();
        let (id, milliseconds) = entry
            .split_once('=')
            .with_context(|| format!("entry {entry:?} is not `worker_group_id=milliseconds`"))?;
        let id = id.trim();
        ensure!(
            !id.is_empty() && id.bytes().all(|byte| byte.is_ascii_digit()),
            "entry {entry:?} has an invalid worker group id"
        );
        let id: u32 = id
            .parse()
            .with_context(|| format!("entry {entry:?} has an invalid worker group id"))?;
        let milliseconds: f64 = milliseconds
            .trim()
            .parse()
            .with_context(|| format!("entry {entry:?} has an invalid RTT"))?;
        let nanoseconds = milliseconds * 1_000_000.0;
        ensure!(
            nanoseconds.is_finite() && nanoseconds > 0.0,
            "entry {entry:?} must carry a finite, positive RTT in milliseconds"
        );
        ensure!(
            overrides.insert(id, nanoseconds).is_none(),
            "worker group {id} appears more than once"
        );
    }
    Ok(overrides)
}

/// Run-owned fixed or actively measured RTT calibration.
pub struct NetworkLatencyRun {
    fixed_mean_rtt_ns: Option<f64>,
    sidecar: Option<Rc<NetworkLatencySidecar>>,
    /// This process's worker group (0 for a single-process run).
    worker_group_id: u32,
    /// This worker group's test-override RTT (ns), validated at construction.
    rtt_override_ns: Option<f64>,
}

impl NetworkLatencyRun {
    /// Validate Config-v2 lowering and the test RTT override, and construct
    /// unique endpoint probes. Runs before any request is sent, so a malformed
    /// override fails the run up front.
    pub fn new(
        benchmark_id: &str,
        spec: &NetworkLatencySpec,
        endpoint_urls: &[String],
        clock: Rc<dyn Clock>,
    ) -> Result<Self> {
        let (worker_group_id, worker_group_count) = worker_group_identity();
        let rtt_override_ns = rtt_override_ns_from_env(worker_group_id, worker_group_count)?;
        let mut run = Self::without_override(benchmark_id, spec, endpoint_urls, clock)?;
        run.worker_group_id = worker_group_id;
        run.rtt_override_ns = rtt_override_ns;
        Ok(run)
    }

    fn without_override(
        benchmark_id: &str,
        spec: &NetworkLatencySpec,
        endpoint_urls: &[String],
        clock: Rc<dyn Clock>,
    ) -> Result<Self> {
        ensure!(
            spec.mean_rtt_ns.is_some() ^ spec.probe.is_some(),
            "network latency requires exactly one of mean_rtt_ns or probe"
        );
        if let Some(mean_rtt_ns) = spec.mean_rtt_ns {
            ensure!(
                mean_rtt_ns.is_finite() && mean_rtt_ns >= 0.0,
                "network latency mean_rtt_ns must be finite and non-negative"
            );
            return Ok(Self {
                fixed_mean_rtt_ns: Some(mean_rtt_ns),
                sidecar: None,
                worker_group_id: 0,
                rtt_override_ns: None,
            });
        }

        let probe_spec = spec.probe.as_ref().ok_or_else(|| {
            anyhow::anyhow!("network latency probing requires a probe specification")
        })?;
        validate_probe_spec(probe_spec)?;
        let mut target_keys = BTreeSet::new();
        let mut targets = Vec::new();
        for endpoint_url in endpoint_urls {
            if let Some(target) = NetworkLatencyTarget::from_endpoint_url(endpoint_url)?
                && target_keys.insert(target.key())
            {
                targets.push(target);
            }
        }
        let probes = targets
            .into_iter()
            .map(|target| {
                Rc::new(TcpConnectProbe::new(clock.clone(), target)) as Rc<dyn NetworkLatencyProbe>
            })
            .collect();
        Ok(Self {
            fixed_mean_rtt_ns: None,
            worker_group_id: 0,
            rtt_override_ns: None,
            sidecar: Some(Rc::new(NetworkLatencySidecar::new(
                benchmark_id,
                clock,
                probe_spec,
                probes,
            ))),
        })
    }

    /// Object-safe lifecycle adapter, absent for a fixed mean.
    pub fn sidecar(&self) -> Option<Rc<dyn ScheduledPhaseSidecar>> {
        self.sidecar
            .as_ref()
            .map(|sidecar| sidecar.clone() as Rc<dyn ScheduledPhaseSidecar>)
    }

    /// Strictly positive fixed/measured RTT delivered before metric export.
    pub fn mean_rtt_ns(&self) -> Option<f64> {
        self.fixed_mean_rtt_ns
            .or_else(|| {
                self.sidecar
                    .as_ref()
                    .and_then(|sidecar| sidecar.state.accumulator.borrow().mean_rtt_ns())
            })
            .filter(|value| value.is_finite() && *value > 0.0)
    }

    /// Sum and count of the successful probe RTTs, `None` for a fixed mean.
    fn probe_rtt_totals(&self) -> Option<SuccessfulRttTotals> {
        self.sidecar
            .as_ref()
            .map(|sidecar| sidecar.state.accumulator.borrow().successful_rtt_totals())
    }

    /// Whether this retained resource owns active probes rather than a fixed RTT.
    pub fn is_active_probe(&self) -> bool {
        self.sidecar.is_some()
    }

    /// Write every active-probe sample in the compatibility shape.
    pub fn write_records_jsonl(&self, path: &Path) -> Result<()> {
        let Some(sidecar) = &self.sidecar else {
            return Ok(());
        };
        let anchor = sidecar.state.utc_anchor.get();
        let dated: Vec<NetworkLatencySample> = sidecar
            .state
            .accumulator
            .borrow()
            .samples()
            .iter()
            .map(|sample| dated_sample(sample, anchor))
            .collect();
        JsonlNetworkLatencyArtifactSink.write(path, &dated)
    }

    /// Project artifact row timestamps onto UTC epoch nanoseconds with the
    /// run's anchor (the oracle's `time.time_ns()`); a virtual clock has none,
    /// so its rows keep the run-clock reading.
    pub fn set_utc_anchor(&self, anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>) {
        if let Some(sidecar) = &self.sidecar {
            sidecar.state.utc_anchor.set(anchor);
        }
    }

    /// Start collection-time JSONL durability after the artifact root exists.
    pub fn activate_jsonl_stream(&self, path: &Path) {
        let Some(sidecar) = &self.sidecar else {
            return;
        };
        if sidecar.state.jsonl_stream.borrow().is_some() {
            return;
        }
        *sidecar.state.jsonl_stream.borrow_mut() = Some(JsonlStream::spawn(
            path.to_path_buf(),
            sidecar.state.clock.clone(),
            FlushPolicy::for_collection_interval(sidecar.state.ping_interval_ns),
        ));
    }

    /// Flush and close the collection-time writer before canonical final export.
    pub async fn finish_jsonl_stream(&self) {
        let Some(sidecar) = &self.sidecar else {
            return;
        };
        let stream = sidecar.state.jsonl_stream.borrow_mut().take();
        if let Some(mut stream) = stream {
            stream.finish().await;
        }
    }
}

fn validate_probe_spec(spec: &NetworkLatencyProbeSpec) -> Result<()> {
    ensure!(
        spec.ping_interval_ns > 0,
        "network latency ping_interval_ns must be positive"
    );
    ensure!(
        spec.connect_timeout_ns > 0,
        "network latency connect_timeout_ns must be positive"
    );
    ensure!(
        spec.complete_topup_timeout_ns >= 0,
        "network latency complete_topup_timeout_ns cannot be negative"
    );
    ensure!(
        spec.min_successful_samples > 0,
        "network latency min_successful_samples must be positive"
    );
    Ok(())
}

/// The sample as an artifact row: its run-clock timestamp projected onto UTC
/// epoch nanoseconds when the run has an anchor. In-memory samples keep the run
/// clock so window queries stay on one timeline.
fn dated_sample(
    sample: &NetworkLatencySample,
    anchor: Option<aiperf_core::clock::UtcMonotonicAnchor>,
) -> NetworkLatencySample {
    let mut dated = sample.clone();
    if let Some(utc_ns) = anchor.and_then(|anchor| anchor.utc_ns_at(sample.timestamp_ns).ok()) {
        dated.timestamp_ns = utc_ns;
    }
    dated
}

trait NetworkLatencyArtifactSink {
    fn write(&self, path: &Path, samples: &[NetworkLatencySample]) -> Result<()>;
}

struct JsonlNetworkLatencyArtifactSink;

impl NetworkLatencyArtifactSink for JsonlNetworkLatencyArtifactSink {
    fn write(&self, path: &Path, samples: &[NetworkLatencySample]) -> Result<()> {
        let mut writer = open_truncated_writer(path)
            .with_context(|| format!("creating network latency export {}", path.display()))?;
        for sample in samples {
            serde_json::to_writer(&mut writer, sample).with_context(|| {
                format!("serializing network latency export {}", path.display())
            })?;
            writer
                .write_all(b"\n")
                .with_context(|| format!("writing network latency export {}", path.display()))?;
        }
        flush_and_sync_data(&mut writer)
            .with_context(|| format!("syncing network latency export {}", path.display()))
    }
}

struct NetworkLatencySidecar {
    state: Rc<NetworkLatencyState>,
}

struct NetworkLatencyState {
    clock: Rc<dyn Clock>,
    ping_interval_ns: i64,
    connect_timeout_ns: i64,
    complete_topup_timeout_ns: i64,
    min_successful_samples: usize,
    probes: Vec<Rc<dyn NetworkLatencyProbe>>,
    accumulator: Rc<RefCell<NetworkLatencyAccumulator>>,
    /// The run's UTC anchor; artifact rows carry wall-clock epoch nanoseconds.
    utc_anchor: Cell<Option<aiperf_core::clock::UtcMonotonicAnchor>>,
    stop: Rc<Notify>,
    cadence_task: RefCell<Option<JoinHandle<()>>>,
    probe_tasks: RefCell<Vec<JoinHandle<()>>>,
    started: Cell<bool>,
    finished: Cell<bool>,
    resolved: Cell<bool>,
    jsonl_stream: RefCell<Option<JsonlStream>>,
    next_probe_sequence: Cell<u64>,
    next_stream_sequence: Cell<u64>,
    pending_stream_rows: RefCell<BTreeMap<u64, Option<Vec<u8>>>>,
}

impl NetworkLatencySidecar {
    fn new(
        benchmark_id: &str,
        clock: Rc<dyn Clock>,
        spec: &NetworkLatencyProbeSpec,
        probes: Vec<Rc<dyn NetworkLatencyProbe>>,
    ) -> Self {
        Self {
            state: Rc::new(NetworkLatencyState {
                clock,
                ping_interval_ns: spec.ping_interval_ns,
                connect_timeout_ns: spec.connect_timeout_ns,
                complete_topup_timeout_ns: spec.complete_topup_timeout_ns,
                min_successful_samples: spec.min_successful_samples,
                probes,
                accumulator: Rc::new(RefCell::new(NetworkLatencyAccumulator::new(Some(
                    benchmark_id.to_string(),
                )))),
                utc_anchor: Cell::new(None),
                stop: Rc::new(Notify::new()),
                cadence_task: RefCell::new(None),
                probe_tasks: RefCell::new(Vec::new()),
                started: Cell::new(false),
                finished: Cell::new(false),
                resolved: Cell::new(false),
                jsonl_stream: RefCell::new(None),
                next_probe_sequence: Cell::new(0),
                next_stream_sequence: Cell::new(0),
                pending_stream_rows: RefCell::new(BTreeMap::new()),
            }),
        }
    }
}

impl ScheduledPhaseSidecar for NetworkLatencySidecar {
    fn start(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let state = self.state.clone();
        Box::pin(async move { state.start().await })
    }

    fn finish(&self) -> aiperf_workloads::timing::LocalPhaseFuture<Result<()>> {
        let state = self.state.clone();
        Box::pin(async move { state.finish().await })
    }
}

impl NetworkLatencyState {
    /// Begin probing for one phase window. Called at the start of every
    /// results phase, so a later profiling phase is probed again; a second call
    /// while a window is open is a no-op.
    async fn start(self: &Rc<Self>) -> Result<()> {
        if self.started.replace(true) {
            return Ok(());
        }
        self.finished.set(false);
        for probe in &self.probes {
            if !self.resolved.get()
                && let Err(error) = probe.resolve().await
            {
                tracing::warn!(
                    target = %probe.target().key(),
                    error = %error,
                    "network latency DNS pre-resolution failed; probes will resolve per connect"
                );
            }
            self.spawn_probe(probe.clone(), self.connect_timeout_ns);
        }
        self.resolved.set(true);
        if self.probes.is_empty() {
            tracing::warn!("network latency enabled but no TCP endpoint targets were discovered");
            return Ok(());
        }

        let state = self.clone();
        *self.cadence_task.borrow_mut() = Some(tokio::task::spawn_local(async move {
            state.collect_on_cadence().await;
        }));
        Ok(())
    }

    async fn collect_on_cadence(self: Rc<Self>) {
        loop {
            let sleep = self.clock.clone().sleep(self.ping_interval_ns);
            let stopped = self.stop.notified();
            tokio::pin!(sleep);
            tokio::pin!(stopped);
            tokio::select! {
                biased;
                () = &mut stopped => return,
                () = &mut sleep => {}
            }
            for probe in &self.probes {
                self.spawn_probe(probe.clone(), self.connect_timeout_ns);
            }
        }
    }

    fn spawn_probe(self: &Rc<Self>, probe: Rc<dyn NetworkLatencyProbe>, timeout_ns: i64) {
        self.probe_tasks
            .borrow_mut()
            .retain(|task| !task.is_finished());
        let state = self.clone();
        let sequence = self.next_probe_sequence.get();
        self.next_probe_sequence.set(sequence.saturating_add(1));
        self.probe_tasks
            .borrow_mut()
            .push(tokio::task::spawn_local(async move {
                let sample = probe.probe_once(timeout_ns).await;
                state.record_sample(sequence, sample).await;
            }));
    }

    /// End this phase window: stop the cadence, abort in-flight probes and top
    /// each target up toward the successful-sample floor. The next phase may
    /// start a fresh window.
    async fn finish(self: &Rc<Self>) -> Result<()> {
        if self.finished.replace(true) {
            return Ok(());
        }
        self.started.set(false);
        let cadence_task = self.cadence_task.borrow_mut().take();
        if let Some(cadence_task) = cadence_task {
            // Notify only a live cadence: a stored permit would stop the next
            // window's cadence the moment it began.
            self.stop.notify_one();
            if let Err(error) = cadence_task.await {
                tracing::warn!(error = %error, "network latency cadence task failed");
            }
        }

        let probe_tasks = std::mem::take(&mut *self.probe_tasks.borrow_mut());
        for task in &probe_tasks {
            if !task.is_finished() {
                task.abort();
            }
        }
        for task in probe_tasks {
            let _ = task.await;
        }
        self.flush_reorder_buffer().await;

        let topup_started_ns = self.clock.now_ns();
        let topup_deadline_ns = topup_started_ns.saturating_add(self.complete_topup_timeout_ns);
        for probe in &self.probes {
            let key = probe.target().key();
            let mut trials = 0usize;
            let maximum_attempts = self.min_successful_samples.saturating_mul(2);
            while self.accumulator.borrow().successful_samples_for(&key)
                < self.min_successful_samples
                && trials < maximum_attempts
            {
                let remaining_ns = topup_deadline_ns.saturating_sub(self.clock.now_ns());
                if remaining_ns <= 0 {
                    break;
                }
                trials += 1;
                let sequence = self.next_probe_sequence.get();
                self.next_probe_sequence.set(sequence.saturating_add(1));
                let sample = probe
                    .probe_once(self.connect_timeout_ns.min(remaining_ns))
                    .await;
                self.record_sample(sequence, sample).await;
            }
            if self.clock.now_ns() >= topup_deadline_ns {
                break;
            }
        }
        Ok(())
    }

    async fn record_sample(&self, sequence: u64, sample: NetworkLatencySample) {
        let row = serde_json::to_vec(&dated_sample(&sample, self.utc_anchor.get()));
        self.accumulator.borrow_mut().add_sample(sample);
        self.pending_stream_rows
            .borrow_mut()
            .insert(sequence, row.ok());
        let rows = self.drain_ordered_rows();
        self.send_rows(rows).await;
    }

    fn drain_ordered_rows(&self) -> Vec<Vec<u8>> {
        let mut rows = Vec::new();
        loop {
            let sequence = self.next_stream_sequence.get();
            let Some(row) = self.pending_stream_rows.borrow_mut().remove(&sequence) else {
                break;
            };
            self.next_stream_sequence.set(sequence.saturating_add(1));
            if let Some(row) = row {
                rows.push(row);
            }
        }
        rows
    }

    async fn flush_reorder_buffer(&self) {
        let rows = std::mem::take(&mut *self.pending_stream_rows.borrow_mut())
            .into_values()
            .flatten()
            .collect();
        self.next_stream_sequence
            .set(self.next_probe_sequence.get());
        self.send_rows(rows).await;
    }

    async fn send_rows(&self, rows: Vec<Vec<u8>>) {
        let sender = self.jsonl_stream.borrow().as_ref().map(JsonlStream::sender);
        let Some(sender) = sender else {
            return;
        };
        sender.send_rows(rows).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rtt_override_parses_per_worker_group_milliseconds_into_nanoseconds() {
        let overrides = parse_rtt_overrides_ns(" 0=0.1, 1=10,2=25 ,3=40").unwrap();
        assert_eq!(
            overrides.into_iter().collect::<Vec<_>>(),
            vec![
                (0, 100_000.0),
                (1, 10_000_000.0),
                (2, 25_000_000.0),
                (3, 40_000_000.0)
            ]
        );
    }

    #[test]
    fn rtt_override_rejects_malformed_entries() {
        for raw in [
            "", "0", "0=", "=1", "x=1", "-1=1", "+1=1", "0=abc", "0=0", "0=-1", "0=NaN", "0=inf",
            "0=1e303", "0=1,0=2", "0=1,",
        ] {
            assert!(
                parse_rtt_overrides_ns(raw).is_err(),
                "{raw:?} should be rejected"
            );
        }
    }

    fn fixed_run(
        mean_rtt_ns: f64,
        worker_group_id: u32,
        override_ns: Option<f64>,
    ) -> NetworkLatencyRun {
        let spec: NetworkLatencySpec =
            serde_json::from_value(serde_json::json!({ "mean_rtt_ns": mean_rtt_ns })).unwrap();
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let mut run = NetworkLatencyRun::without_override("bench", &spec, &[], clock).unwrap();
        run.worker_group_id = worker_group_id;
        run.rtt_override_ns = override_ns;
        run
    }

    #[test]
    fn resolve_applies_this_worker_groups_override() {
        let run = fixed_run(1_000_000.0, 2, Some(25_000_000.0));
        assert_eq!(
            resolve_worker_group_network_rtt(Some(&run)),
            Some(WorkerGroupNetworkRtt {
                worker_group_id: 2,
                rtt_ns: Some(25_000_000.0),
                probe_summary: None,
            })
        );
    }

    #[test]
    fn resolve_keeps_the_fixed_mean_for_an_unlisted_worker_group() {
        let run = fixed_run(1_000_000.0, 1, None);
        assert_eq!(
            resolve_worker_group_network_rtt(Some(&run)),
            Some(WorkerGroupNetworkRtt {
                worker_group_id: 1,
                rtt_ns: Some(1_000_000.0),
                probe_summary: None,
            })
        );
    }

    #[test]
    fn resolve_is_absent_when_network_latency_is_disabled() {
        assert_eq!(resolve_worker_group_network_rtt(None), None);
    }

    #[test]
    fn resolve_drops_a_zero_fixed_mean() {
        // A fixed mean of 0 is valid config but cannot adjust anything.
        let run = fixed_run(0.0, 0, None);
        assert_eq!(
            resolve_worker_group_network_rtt(Some(&run)),
            Some(WorkerGroupNetworkRtt {
                worker_group_id: 0,
                rtt_ns: None,
                probe_summary: None,
            })
        );
    }

    #[test]
    fn probe_summary_needs_a_host_and_poolable_totals() {
        let totals = SuccessfulRttTotals {
            sum_ns: 30.0,
            count: 3,
        };
        assert_eq!(
            probe_rtt_summary(totals, Some("node-a".to_string())),
            Some(ProbeRttSummary {
                host: "node-a".to_string(),
                sum_ns: 30.0,
                count: 3,
            })
        );
        assert_eq!(probe_rtt_summary(totals, None), None);
        assert_eq!(
            probe_rtt_summary(SuccessfulRttTotals::default(), Some("a".into())),
            None
        );
    }

    #[cfg(unix)]
    #[test]
    fn local_host_name_is_non_empty_and_bounded() {
        let host = local_host_name().expect("the test host has a readable name");
        assert!(!host.is_empty() && host.len() <= MAX_PROBE_HOST_BYTES);
    }

    #[tokio::test]
    async fn parity_network_latency_artifacts_exclude_raw_url_credentials() {
        let temporary = tempfile::tempdir().unwrap();
        let output = temporary
            .path()
            .join("profile_export_network_latency.jsonl");
        let spec = NetworkLatencySpec {
            mean_rtt_ns: None,
            probe: Some(NetworkLatencyProbeSpec {
                ping_interval_ns: 1_000_000_000,
                connect_timeout_ns: 1_000_000_000,
                complete_topup_timeout_ns: 0,
                min_successful_samples: 1,
                records_path: output.clone(),
            }),
        };
        let endpoint_urls = vec![
            "https://user:password-sentinel@host.test/v1beta?key=AIzaSyLIVE&token=token-sentinel&sig=sig-sentinel&tenant=blue".to_owned(),
        ];
        let run = NetworkLatencyRun::without_override(
            "bench",
            &spec,
            &endpoint_urls,
            Rc::new(aiperf_core::clock::SimClock::new()),
        )
        .unwrap();
        let state = &run.sidecar.as_ref().unwrap().state;
        // An expired deadline produces a real probe sample without DNS/network I/O.
        let sample = state.probes[0].probe_once(0).await;
        state.record_sample(0, sample).await;
        run.write_records_jsonl(&output).unwrap();
        let jsonl = std::fs::read_to_string(output).unwrap();
        let summary = serde_json::to_string(&state.accumulator.borrow().export_results()).unwrap();
        for artifact in [&jsonl, &summary] {
            for secret in [
                "password-sentinel",
                "AIzaSyLIVE",
                "token-sentinel",
                "sig-sentinel",
            ] {
                assert!(
                    !artifact.contains(secret),
                    "raw credential reached the artifact"
                );
            }
            assert!(artifact.contains("tenant=blue"));
            let value: serde_json::Value = serde_json::from_str(artifact).unwrap();
            assert!(value.is_object());
        }
        assert_eq!(state.accumulator.borrow().export_results().count, 1);
    }

    #[cfg(unix)]
    #[test]
    fn final_jsonl_sink_rejects_symlink_swapped_destination() {
        use std::os::unix::fs::symlink;

        let temporary = tempfile::tempdir().unwrap();
        let outside = temporary.path().join("outside.jsonl");
        std::fs::write(&outside, "sentinel\n").unwrap();
        let output = temporary.path().join("network.jsonl");
        symlink(&outside, &output).unwrap();

        let result = JsonlNetworkLatencyArtifactSink.write(&output, &[]);

        assert!(result.is_err());
        assert_eq!(std::fs::read_to_string(outside).unwrap(), "sentinel\n");
    }
}
