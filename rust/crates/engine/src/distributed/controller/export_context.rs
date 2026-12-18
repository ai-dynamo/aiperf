// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The distributed controller's one export context per run, as a typestate.
//!
//! Live MLflow and the final exporter plane must share one artifact directory
//! and one lowered export config. Otherwise final MLflow cannot adopt the live
//! run's identity, and in-run updates such as the replay-incomplete marking
//! never reach the final artifacts. The types make that hold by construction:
//!
//! - [`ControllerExportContext::resolve`] is the only constructor; the fields
//!   are private to this module, and nothing here is `Clone` or `Copy`.
//! - Starting live delivery consumes the context and yields the one
//!   [`LiveControllerExports`] handle. With `mlflow` that is
//!   [`ControllerExportContext::prepare_mlflow`]; without it,
//!   [`ControllerExportContext::without_live_delivery`] is the only path.
//! - [`LiveControllerExports::run_final`] consumes that handle, so the final
//!   exporters always run on the value that live preparation produced.
//! - The handle's only `&mut self` method edits the replay-completion envelope
//!   in place; no method can replace the directory or the whole config.

use std::path::PathBuf;
#[cfg(feature = "mlflow")]
use std::rc::Rc;

#[cfg(feature = "mlflow")]
use aiperf_core::clock::Clock;
use aiperf_core::model::metrics::report::NativeReport;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_results::export::ExporterRegistry;
use aiperf_results::report::model::exporter::ExporterOutcome;
use anyhow::{Result, anyhow};

#[cfg(feature = "mlflow")]
use crate::distributed::mlflow_live::ControllerMlflowLiveRun;

/// A resolved export context that has not started live delivery yet.
///
/// Runtime's resolver is crate-private, so distributed mirrors its external
/// `AIPERF_EXPORT_SUBDIR` contract here and resolves it once per run.
pub(super) struct ControllerExportContext {
    artifact_dir: PathBuf,
    config: Result<ExportConfig>,
}

impl ControllerExportContext {
    /// Resolve the run's export directory and lowered export config.
    ///
    /// A lowering failure is kept rather than returned: live delivery then
    /// reports it, and the final exporters fail with it, without failing the
    /// run before its report exists.
    pub(super) fn resolve(
        run: &aiperf_core::config::model::BenchmarkRun,
        secret_values: &aiperf_core::model::exchange::redact::SecretValues,
        corpus: Option<&crate::kernel::distributed_hooks::DistributedCorpusFacts>,
    ) -> Self {
        let artifact_dir = match std::env::var("AIPERF_EXPORT_SUBDIR") {
            Ok(subdir) if !subdir.is_empty() => run.artifact_dir.join(subdir),
            _ => run.artifact_dir.clone(),
        };
        Self {
            artifact_dir,
            config: super::distributed_export_config(run, secret_values, corpus),
        }
    }

    /// The resolved export directory, for the controller test probe.
    #[cfg(all(feature = "test-util", feature = "mlflow"))]
    pub(super) fn artifact_dir(&self) -> &std::path::Path {
        &self.artifact_dir
    }

    /// Start live delivery: prepare the controller-owned MLflow live run from
    /// this context and hand the same context on to the final exporters.
    ///
    /// The handle is returned even when preparation fails, because the final
    /// exporters still run; the caller decides how to report the failure.
    #[cfg(feature = "mlflow")]
    pub(super) async fn prepare_mlflow(
        self,
        clock: Rc<dyn Clock>,
    ) -> (
        LiveControllerExports,
        Result<Option<ControllerMlflowLiveRun>>,
    ) {
        let live = match &self.config {
            Ok(config) => {
                ControllerMlflowLiveRun::prepare(
                    config.mlflow.clone(),
                    self.artifact_dir.clone(),
                    clock,
                )
                .await
            }
            Err(error) => Err(anyhow!("{error:#}")),
        };
        (LiveControllerExports { context: self }, live)
    }

    /// Hand the context on to the final exporters in a build without live
    /// delivery.
    #[cfg(not(feature = "mlflow"))]
    pub(super) fn without_live_delivery(self) -> LiveControllerExports {
        LiveControllerExports { context: self }
    }
}

/// The run's export context after live delivery started; the only value the
/// final exporter plane accepts.
pub(super) struct LiveControllerExports {
    context: ControllerExportContext,
}

impl LiveControllerExports {
    /// The lowered export config, or the error that prevented lowering it.
    pub(super) fn config(&self) -> Result<&ExportConfig> {
        self.context
            .config
            .as_ref()
            .map_err(|error| anyhow!("{error:#}"))
    }

    /// Mark the submission envelope incomplete after a replay ended early, so
    /// the final exporters publish the run as not comparable.
    pub(super) fn mark_replay_incomplete(&mut self) {
        if let Ok(config) = self.context.config.as_mut() {
            crate::runtime::coordinator::apply_replay_completion_outcome(
                &mut config.genai_perf.envelope,
                Some(false),
            );
        }
    }

    /// Run the final exporter plane on this run's one export context.
    ///
    /// Returns the outcomes and the config they were rendered with, for
    /// post-export consumers such as the console summary.
    pub(super) fn run_final(
        self,
        exporters: &ExporterRegistry,
        report: &NativeReport,
    ) -> Result<(Vec<ExporterOutcome>, ExportConfig)> {
        let ControllerExportContext {
            artifact_dir,
            config,
        } = self.context;
        let _ = std::fs::create_dir_all(&artifact_dir);
        let config = config?;
        let outcomes = exporters.run_collect(report, &artifact_dir, &config);
        Ok((outcomes, config))
    }
}

#[cfg(all(test, feature = "mlflow"))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use super::*;

    fn context(artifact_dir: PathBuf, config: Result<ExportConfig>) -> ControllerExportContext {
        ControllerExportContext {
            artifact_dir,
            config,
        }
    }

    fn submission_config() -> ExportConfig {
        let mut config = ExportConfig::default();
        config.genai_perf.envelope.submission = Some(
            aiperf_core::model::report::aggregate_output::ScenarioSubmission {
                submission_valid: true,
                ..Default::default()
            },
        );
        config
    }

    fn prepare(
        context: ControllerExportContext,
    ) -> (
        LiveControllerExports,
        Result<Option<ControllerMlflowLiveRun>>,
    ) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime");
        let local = tokio::task::LocalSet::new();
        local.block_on(
            &runtime,
            context.prepare_mlflow(crate::distributed::frozen_clock::FrozenClock::new()),
        )
    }

    #[test]
    fn live_preparation_hands_its_own_context_to_the_final_exporters() {
        let root = tempfile::tempdir().expect("artifact root");
        let artifact_dir = root.path().join("exports");
        let (mut exports, live) = prepare(context(artifact_dir.clone(), Ok(submission_config())));
        assert!(
            live.expect("disabled MLflow prepares cleanly").is_none(),
            "MLflow is disabled, so no live run starts"
        );

        // The replay-incomplete marking applied between live and final must be
        // what the final exporters render with.
        exports.mark_replay_incomplete();
        let report = NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let (outcomes, rendered) = exports
            .run_final(&ExporterRegistry::new(), &report)
            .expect("final exporters run on the resolved config");

        assert!(outcomes.is_empty(), "an empty registry runs no exporter");
        assert!(
            artifact_dir.is_dir(),
            "final export creates the live artifact directory"
        );
        let submission = rendered
            .genai_perf
            .envelope
            .submission
            .as_ref()
            .expect("submission survives to the final exporters");
        assert!(!submission.submission_valid);
        assert_eq!(submission.submission_invalid_reasons, ["incomplete_replay"]);
        assert_eq!(
            rendered
                .genai_perf
                .envelope
                .runtime_submission_invalid_reasons,
            ["incomplete_replay"]
        );
    }

    #[test]
    fn unresolved_config_fails_live_and_final_with_the_same_error() {
        let root = tempfile::tempdir().expect("artifact root");
        let (exports, live) = prepare(context(
            root.path().to_path_buf(),
            Err(anyhow!("export lowering failed")),
        ));

        let Err(live_error) = live else {
            panic!("live delivery must report the lowering error");
        };
        assert!(format!("{live_error:#}").contains("export lowering failed"));
        assert!(exports.config().is_err());
        let report = NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let Err(final_error) = exports.run_final(&ExporterRegistry::new(), &report) else {
            panic!("final exporters must report the lowering error");
        };
        assert!(format!("{final_error:#}").contains("export lowering failed"));
    }
}
