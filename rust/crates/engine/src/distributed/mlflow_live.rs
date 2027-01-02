// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-owned native MLflow live delivery for distributed execution.

use std::path::PathBuf;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::model::report::export_config::MlflowExportConfig;
use aiperf_core::protocol::runner_v2::event::MetricsSnapshotV2;
use aiperf_results::export::mlflow::{
    MlflowEmitDisposition, MlflowLiveConfig, MlflowLiveControl, MlflowLiveHandle,
    MlflowLiveOutcome, MlflowLiveService,
};
use aiperf_results::report::model::exporter::ExporterOutcome;

const DEFAULT_QUEUE_CAPACITY: usize = 250;
const DEFAULT_MAX_BATCH_RECORDS: usize = 500;
const DEFAULT_FLUSH_INTERVAL_NS: i64 = 2_000_000_000;
const DEFAULT_REQUEST_TIMEOUT_NS: i64 = 10_000_000_000;

/// One distributed controller's native MLflow live service and lifecycle.
pub(crate) struct ControllerMlflowLiveRun {
    handle: MlflowLiveHandle,
    control: MlflowLiveControl,
    task: Option<tokio::task::JoinHandle<MlflowLiveOutcome>>,
    clock: Rc<dyn Clock>,
}

impl ControllerMlflowLiveRun {
    /// Prepare and activate one controller-owned service when MLflow is enabled.
    pub(crate) async fn prepare(
        export: MlflowExportConfig,
        artifact_dir: PathBuf,
        clock: Rc<dyn Clock>,
    ) -> anyhow::Result<Option<Self>> {
        if !export.enabled || export.tracking_uri.is_none() {
            return Ok(None);
        }
        let prepared = MlflowLiveService::prepare(
            MlflowLiveConfig {
                export,
                artifact_dir,
                queue_capacity: DEFAULT_QUEUE_CAPACITY,
                max_batch_records: DEFAULT_MAX_BATCH_RECORDS,
                flush_interval_ns: DEFAULT_FLUSH_INTERVAL_NS,
                request_timeout_ns: DEFAULT_REQUEST_TIMEOUT_NS,
            },
            clock.clone(),
        )
        .await?;
        let (service, handle, control) = prepared.into_parts();
        let service_clock = clock.clone();
        let task = tokio::task::spawn_local(async move { service.run(service_clock).await });
        Ok(Some(Self {
            handle,
            control,
            task: Some(task),
            clock,
        }))
    }

    /// Emit one already-merged absolute controller snapshot.
    pub(crate) fn emit_snapshot(&self, snapshot: &MetricsSnapshotV2, phase: Option<&str>) {
        let mut evicted = 0_u64;
        let mut closed = 0_u64;
        for (name, value) in &snapshot.metrics {
            let Some(value) = value else {
                continue;
            };
            let Some(name) = canonical_timing_metric_name(name) else {
                continue;
            };
            match self.handle.emit_snapshot(name, *value, phase) {
                MlflowEmitDisposition::Accepted => {}
                MlflowEmitDisposition::Evicted => evicted += 1,
                MlflowEmitDisposition::Closed => closed += 1,
                MlflowEmitDisposition::Dropped => {}
            }
        }
        if evicted > 0 || closed > 0 {
            tracing::warn!(
                evicted,
                closed,
                snapshot_revision = snapshot.revision,
                "native MLflow live snapshot was only partially accepted"
            );
        }
    }

    /// Close ingress before the authoritative controller report commit.
    pub(crate) fn seal(&self) {
        self.handle.seal();
    }

    /// Join the bounded live service after the report commit succeeds.
    pub(crate) async fn release_after_report_commit(&mut self) {
        self.seal();
        self.join("after report commit").await;
    }

    /// Abort a failed controller run and mark its backend MLflow run `KILLED`.
    pub(crate) async fn abort(&mut self) {
        let outcome = self.control.abort(self.clock.clone()).await;
        if outcome.termination_failures > 0 {
            tracing::warn!(
                termination_attempts = outcome.termination_attempts,
                termination_failures = outcome.termination_failures,
                "native MLflow failed-run termination was incomplete"
            );
        }
        self.join("after failed-run abort").await;
    }

    /// Kill the retained live run when its final MLflow exporter failed.
    pub(crate) async fn abort_after_failed_final_export(&mut self, outcomes: &[ExporterOutcome]) {
        if outcomes
            .iter()
            .any(|outcome| outcome.descriptor_id == "mlflow" && !outcome.success)
        {
            tracing::warn!(
                "final native MLflow export failed; marking the controller-owned live run KILLED"
            );
            self.abort().await;
        }
    }

    async fn join(&mut self, reason: &'static str) {
        let Some(task) = self.task.take() else {
            return;
        };
        match task.await {
            Ok(outcome) => tracing::debug!(
                attempted_batches = outcome.attempted_batches,
                delivered_batches = outcome.delivered_batches,
                failed_batches = outcome.failed_batches,
                queue_evicted_events = outcome.queue_evicted_events,
                buffer_evicted_points = outcome.buffer_evicted_points,
                reason,
                "native MLflow distributed live service stopped"
            ),
            Err(error) => tracing::warn!(
                error = %error,
                reason,
                "native MLflow distributed live service task failed"
            ),
        }
    }
}

fn canonical_timing_metric_name(snapshot_name: &str) -> Option<&'static str> {
    match snapshot_name {
        "requests_issued" => Some("aiperf.timing.requests.sent"),
        "requests_completed" => Some("aiperf.timing.requests.completed"),
        "requests_errored" => Some("aiperf.timing.requests.errors"),
        "concurrency_in_flight" => Some("aiperf.timing.requests.in_flight"),
        _ => None,
    }
}

impl Drop for ControllerMlflowLiveRun {
    fn drop(&mut self) {
        self.handle.seal();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ControllerMlflowLiveRun, MlflowExportConfig};

    #[test]
    fn disabled_controller_mlflow_is_inert() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime");
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async {
            let prepared = ControllerMlflowLiveRun::prepare(
                MlflowExportConfig::default(),
                tempfile::tempdir().expect("artifact fixture").keep(),
                crate::distributed::frozen_clock::FrozenClock::new(),
            )
            .await
            .expect("disabled MLflow is valid");
            assert!(prepared.is_none());
        });
    }
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;
