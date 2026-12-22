// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to the controller's actual MLflow lifecycle.

use super::*;

/// The production live service, retaining its actual task and clock ownership.
pub struct MlflowLiveRun(pub(crate) super::ControllerMlflowLiveRun);

impl MlflowLiveRun {
    /// Prepare the actual controller-owned service.
    pub async fn prepare(
        export: MlflowExportConfig,
        artifact_dir: PathBuf,
        clock: Rc<dyn Clock>,
    ) -> anyhow::Result<Option<Self>> {
        super::ControllerMlflowLiveRun::prepare(export, artifact_dir, clock)
            .await
            .map(|live| live.map(Self))
    }

    /// Emit an accepted controller snapshot through the real service.
    pub fn emit_snapshot(&self, snapshot: &MetricsSnapshotV2, phase: Option<&str>) {
        self.0.emit_snapshot(snapshot, phase);
    }

    /// Seal the actual ingress before report publication.
    pub fn seal(&self) {
        self.0.seal();
    }

    /// Join the real service after the report commit.
    pub async fn release_after_report_commit(&mut self) {
        self.0.release_after_report_commit().await;
    }

    /// Abort the real service and terminate its backend run.
    pub async fn abort(&mut self) {
        self.0.abort().await;
    }

    /// Apply the production final-export failure policy.
    pub async fn abort_after_failed_final_export(&mut self, outcomes: &[ExporterOutcome]) {
        self.0.abort_after_failed_final_export(outcomes).await;
    }
}

/// The actual publication selected by the controller merger.
pub struct PublishedSnapshot {
    /// Accepted absolute metrics snapshot.
    pub snapshot: MetricsSnapshotV2,
    /// Coarse phase suffix selected from the worker-group inventory.
    pub phase: Option<String>,
}

impl crate::distributed::controller::ControllerLiveMerger {
    /// Exercise the real full-coverage publication decision.
    pub fn publish_with_phase_for_probe(
        &mut self,
        sequencer: &crate::kernel::event_writer::Sequencer,
        now_ns: i64,
        stale_after_ns: i64,
    ) -> Option<PublishedSnapshot> {
        self.publish_with_phase(sequencer, now_ns, stale_after_ns)
            .map(|publication| PublishedSnapshot {
                snapshot: publication.snapshot,
                phase: publication.phase,
            })
    }
}

/// Run the actual final export plane after artifact consolidation.
pub fn run_final_controller_exporters(
    exporters: &aiperf_results::export::ExporterRegistry,
    report: &aiperf_core::model::metrics::report::NativeReport,
    artifact_dir: &std::path::Path,
    export_config: &aiperf_core::model::report::export_config::ExportConfig,
) -> Vec<ExporterOutcome> {
    exporters.run_collect(report, artifact_dir, export_config)
}
