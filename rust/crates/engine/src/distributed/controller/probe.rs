// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to actual controller process, scratch and hub ownership.

use super::*;

/// Project the actual merged root errors without duplicating controller logic.
pub fn merged_report_errors(
    merged: &aiperf_results::metrics::MetricsAccumulator,
) -> Vec<aiperf_core::model::report::report_output::ReportError> {
    super::merged_report_errors(merged)
}

/// Publish the actual terminal heartbeat artifact beside an already committed report.
pub fn write_merged_heartbeat_sidecar(
    report_path: &Path,
    heartbeats: BTreeMap<u32, MetricsHeartbeat>,
    report: &NativeReport,
) -> Result<()> {
    super::write_merged_heartbeat_sidecar(report_path, heartbeats, report)
}

/// The real controller process watcher owner.
#[derive(Default)]
pub struct ProcessWatchers(super::ControllerProcessWatchers);
impl ProcessWatchers {
    /// Transfer a real process to the production worker watcher.
    #[cfg(unix)]
    pub fn watch_local_worker(&mut self, child: tokio::process::Child, group: u32) {
        self.0
            .watch_worker_group(WorkerGroupHandle::from_local_child(child, group));
    }
    /// Spawn the integration-owned blocking fixture on the actual watcher set.
    pub fn spawn_blocking(&mut self, watcher: impl FnOnce() -> String + Send + 'static) {
        self.0.tasks.spawn_blocking(watcher);
    }
    /// Await the actual process-failure stream.
    pub async fn recv_failure(&mut self) -> Option<String> {
        self.0.recv_failure().await
    }
    /// Publish START through the real startup transition, exactly as the controller does.
    pub fn publish_start(&self) -> Result<(), String> {
        self.0.publish_start(|| Some(())).map(|_| ())
    }
    /// Require observed terminal evidence from the actual owner map and exit census.
    #[cfg(unix)]
    pub async fn terminate_pending(&self, pending: &BTreeSet<u32>, budget: Duration) -> Result<()> {
        let owners = self.0.termination.borrow().clone();
        super::ControllerProcessWatchers::terminate_pending(
            &owners,
            &self.0.observed_exits,
            pending,
            budget,
        )
        .await
    }
    /// Use the actual abort-and-drain path with an authored cleanup budget.
    pub async fn shutdown_with_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.0.shutdown_after_abort(timeout).await
    }
}

/// The actual private scratch-directory lease.
pub struct ScratchLease(super::ControllerScratchLease);
impl ScratchLease {
    /// Allocate through the production private-directory owner.
    pub fn new() -> Result<Self> {
        super::private_controller_scratch_lease().map(Self)
    }
    /// Borrow the actual owned directory path.
    pub fn path(&self) -> &Path {
        self.0.path()
    }
    /// Retain the actual lease after incomplete teardown, without releasing its files.
    pub fn retain_after_incomplete_teardown(self) -> PathBuf {
        super::retain_controller_sources_for_recovery(self.0, None)
    }
}

/// Execute the production exclusive/no-follow start-marker publication.
pub async fn record_controller_start_marker(path: &Path) -> Result<()> {
    super::record_controller_start_marker(path).await
}

/// Actual local binding resources, preserving the managed directory guard.
pub struct Binding {
    /// The production transport listener configuration.
    pub bind: BindSpec,
    /// The production worker coordinate.
    pub worker_group_coordinate: String,
    /// The actual directory lease retained through transport shutdown.
    pub local_uds_dir: Option<tempfile::TempDir>,
}
/// Resolve the production same-host binding under the integration child's environment.
pub fn local_binding() -> Result<Binding> {
    let binding = super::controller_bind_and_endpoint(false, None)?;
    Ok(Binding {
        bind: binding.bind,
        worker_group_coordinate: binding.worker_group_coordinate,
        local_uds_dir: binding.local_uds_dir,
    })
}

/// Retained production pull-plane lifetime when a hub fixture enables it.
pub struct PullPlane {
    _inner: super::HubPullPlane,
}
/// All actual owners returned by production hub bootstrap.
pub type HubOwners = (
    VeloControllerTransport,
    Option<crate::distributed::artifact_velo::ArtifactVeloReceiver>,
    crate::distributed::hub::HubServer,
    Option<PullPlane>,
);
/// Build the real hub with its actual admission and artifact receiver.
pub async fn build_distributed_hub(
    velo: Arc<velo::Velo>,
    admission: crate::distributed::admission_probe::Admission,
    endpoint: String,
    artifact_mount: Option<(PathBuf, std::collections::HashSet<String>)>,
) -> Result<HubOwners> {
    let (transport, receiver, server, pull) = super::build_distributed_hub(
        velo,
        admission.0,
        endpoint,
        artifact_mount,
        None,
        None,
        // A probe hub takes an OS-assigned loopback port rather than the value of
        // the bind override, so a probe can never collide with a real controller's
        // configured listener.
        std::net::SocketAddr::from(([127, 0, 0, 1], 0)),
    )
    .await?;
    Ok((
        transport,
        receiver,
        server,
        pull.map(|inner| PullPlane { _inner: inner }),
    ))
}

/// The actual controller export context, before live delivery starts.
#[cfg(feature = "mlflow")]
pub struct ExportContext(super::ControllerExportContext);
#[cfg(feature = "mlflow")]
impl ExportContext {
    /// Resolve the actual controller artifact directory and exporter policy once.
    pub fn resolve(
        run: &aiperf_core::config::model::BenchmarkRun,
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
    ) -> Self {
        Self(super::ControllerExportContext::resolve(run, secrets, None))
    }
    /// Borrow the production resolved artifact directory.
    pub fn artifact_dir(&self) -> &Path {
        self.0.artifact_dir()
    }
    /// Start live delivery through the production context, consuming it into
    /// the one handle the final exporters accept.
    pub async fn prepare_mlflow(
        self,
        clock: Rc<dyn Clock>,
    ) -> (
        LiveExports,
        Result<Option<crate::distributed::mlflow_live_probe::MlflowLiveRun>>,
    ) {
        let (exports, live) = self.0.prepare_mlflow(clock).await;
        (
            LiveExports(exports),
            live.map(|live| live.map(crate::distributed::mlflow_live_probe::MlflowLiveRun)),
        )
    }
}

/// The actual controller export context after live delivery started.
#[cfg(feature = "mlflow")]
pub struct LiveExports(super::export_context::LiveControllerExports);
#[cfg(feature = "mlflow")]
impl LiveExports {
    /// Run authoritative final exporters on the context live delivery used.
    pub fn run_final(
        self,
        exporters: &aiperf_results::export::ExporterRegistry,
        report: &NativeReport,
    ) -> Result<Vec<aiperf_results::report::model::exporter::ExporterOutcome>> {
        self.0
            .run_final(exporters, report)
            .map(|(outcomes, _)| outcomes)
    }
}

/// Drive the production checkpoint queue, writer thread, assembler and receipt.
pub struct RequestCheckpointWriter(super::RequestCheckpointWriter);

impl RequestCheckpointWriter {
    /// Construct the real controller-local live writer and pinned retirement custody.
    pub async fn new(
        results_root: PathBuf,
        output: PathBuf,
        interval_ns: i64,
        worker_group_count: u32,
    ) -> Self {
        Self(
            super::RequestCheckpointWriter::new(
                results_root,
                output,
                interval_ns,
                worker_group_count,
            )
            .await,
        )
    }

    /// Offer one authenticated checkpoint message to the production writer queue.
    pub fn accept(
        &mut self,
        message: crate::distributed::transport::WorkerGroupMessage,
        now_ns: i64,
    ) -> Result<()> {
        match message {
            crate::distributed::transport::WorkerGroupMessage::RequestCheckpointChunk(chunk) => {
                self.0.accept_chunk(*chunk, now_ns);
            }
            crate::distributed::transport::WorkerGroupMessage::RequestCheckpointBundle(bundle) => {
                self.0.accept_bundle(*bundle, now_ns);
            }
            _ => anyhow::bail!("not a request-checkpoint message"),
        }
        Ok(())
    }

    /// Close the production queue and return its actual receipt and degradation.
    pub async fn close(
        self,
    ) -> (
        Option<aiperf_core::fsio::results_root::LiveRequestCheckpointReceipt>,
        Option<String>,
    ) {
        self.0.close(&BTreeMap::new()).await
    }
}
