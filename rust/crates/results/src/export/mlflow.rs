// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! MLflow REST and local FileStore run tracker.
//!
//! Creates or attaches an MLflow run and logs the configured params, per-stat
//! metrics (`metric.tag` for avg, `metric.tag.<stat>` for the rest), tags
//! (`aiperf.version`, `benchmark_id`, `aiperf.was_cancelled`, user tags), and
//! uploads the artifact bundle. Two tracking backends are supported:
//!
//! * `http(s)://` — the MLflow REST API (`/api/2.0/mlflow/*`), with artifact
//!   upload through the `mlflow-artifacts` proxy when the created run's
//!   `artifact_uri` uses the `mlflow-artifacts:` scheme.
//! * `file://` — the on-disk `FileStore` layout MLflow itself reads
//!   (`<root>/<experiment_id>/<run_id>/{meta.yaml,metrics,params,tags,artifacts}`),
//!   enabling end-to-end validation with no server. Experiment and run ids
//!   are derived from the experiment name and the run identity rather than
//!   drawn at random, and a run directory is claimed by exclusive creation.
//!
//! Metric keys use the bare tag for averages and `tag.stat` for other selected
//! stats. Diagnostic metrics (the HTTP timing/transport, streaming, usage, and
//! vendor energy/efficiency families in `SYSTEM_METRIC_TAGS`) are grouped
//! under the `system/` namespace at export naming time only; primary, custom,
//! and timestamp metric names stay unchanged, as do the `aiperf.*` bookkeeping
//! metrics. Any duplicate key after namespace normalization and stat
//! suffixing — including a collision with the reserved `aiperf.*` keys — is an
//! export error naming both sources. Endpoint, timing, CLI, and identity values
//! absent from `NativeReport` are supplied through [`MlflowExportConfig`] and
//! forwarded verbatim.
//!
//! REST export runs on a short-lived current-thread runtime under one overall
//! timeout. Failure logs a warning and returns an error.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::report::model::exporter::Exporter;
use crate::report::model::exporter::ExporterFailurePolicy;
use crate::report::model::exporter::FileExport;
use crate::report::model::exporter::FileExportOrder;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout_at;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_config::MlflowExportConfig;
use aiperf_core::model::report::export_sdk::{
    CanonicalReportStats, default_run_name, flatten_report_stats,
};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_output::SummarySeries;
use aiperf_core::model::report::report_output::finite_guarded;
use aiperf_core::model::report::report_output::summary_series;
use aiperf_core::model::report::report_view::ReportView;
mod live;
mod metadata;

#[cfg(test)]
pub(crate) use live::mlflow_retry_delay_ns;
pub use live::{
    MlflowEmitDisposition, MlflowLiveAbortOutcome, MlflowLiveConfig, MlflowLiveControl,
    MlflowLiveHandle, MlflowLiveOutcome, MlflowLivePrepared, MlflowLiveService,
};

/// Percentile keys logged to MLflow, in payload order. Other percentiles are omitted.
const PERCENTILE_STAT_KEYS: &[&str] =
    &["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"];

/// Diagnostic metric tags grouped under the `system/` namespace at MLflow
/// export naming time (upstream `_SYSTEM_METRIC_TAGS`, ai-dynamo/aiperf
/// 31a80897). The grouping is an export naming policy only: it never renames
/// the source [`ReportView`] metrics, and console visibility / INTERNAL flags
/// are independent — timestamps stay top-level metrics. Entries are resolved
/// through [`MetricTagId`], so a catalog rename that drops one of these
/// spellings fails to compile here instead of silently shrinking the
/// namespace. Custom metrics are never members; a custom metric whose name
/// exactly matches a classified built-in spelling follows that built-in,
/// matching upstream string-membership semantics.
const SYSTEM_METRIC_TAGS: &[MetricTagId] = &[
    // HTTP timing and transport counters.
    MetricTagId::HttpReqBlocked,
    MetricTagId::HttpReqDnsLookup,
    MetricTagId::HttpReqConnecting,
    MetricTagId::HttpReqSending,
    MetricTagId::HttpReqWaiting,
    MetricTagId::HttpReqReceiving,
    MetricTagId::HttpReqDuration,
    MetricTagId::HttpReqConnectionOverhead,
    MetricTagId::HttpReqTotal,
    MetricTagId::HttpReqDataSent,
    MetricTagId::HttpReqDataReceived,
    MetricTagId::HttpReqChunksSent,
    MetricTagId::HttpReqChunksReceived,
    MetricTagId::HttpReqConnectionReused,
    // Internal run diagnostics.
    MetricTagId::CreditDropLatency,
    MetricTagId::InterChunkLatency,
    MetricTagId::ErrorInputSequenceLength,
    MetricTagId::TotalErrorInputSequenceLength,
    MetricTagId::NumImages,
    MetricTagId::VideoPeakMemory,
    // Per-request endpoint usage.
    MetricTagId::UsagePromptTokens,
    MetricTagId::UsageCompletionTokens,
    MetricTagId::UsageTotalTokens,
    MetricTagId::UsageReasoningTokens,
    MetricTagId::UsagePromptCacheReadTokens,
    MetricTagId::UsagePromptCacheWriteTokens,
    MetricTagId::UsagePromptCacheMissTokens,
    MetricTagId::UsagePromptAudioTokens,
    MetricTagId::UsageCompletionAudioTokens,
    MetricTagId::UsagePromptAudioSeconds,
    MetricTagId::UsageToolUsePromptTokens,
    MetricTagId::UsageAcceptedPredictionTokens,
    MetricTagId::UsageRejectedPredictionTokens,
    // Run-total endpoint usage.
    MetricTagId::TotalUsagePromptTokens,
    MetricTagId::TotalUsageCompletionTokens,
    MetricTagId::TotalUsageTotalTokens,
    MetricTagId::TotalUsageReasoningTokens,
    MetricTagId::TotalUsagePromptCacheReadTokens,
    MetricTagId::TotalUsagePromptCacheWriteTokens,
    MetricTagId::TotalUsagePromptCacheMissTokens,
    MetricTagId::TotalUsagePromptAudioTokens,
    MetricTagId::TotalUsageCompletionAudioTokens,
    MetricTagId::TotalUsagePromptAudioSeconds,
    MetricTagId::TotalUsageToolUsePromptTokens,
    MetricTagId::TotalUsageAcceptedPredictionTokens,
    MetricTagId::TotalUsageRejectedPredictionTokens,
    // Usage aggregates and client/server discrepancy diagnostics.
    MetricTagId::OverallUsagePromptCacheReadPct,
    MetricTagId::UsagePromptTokensDiffPct,
    MetricTagId::UsageCompletionTokensDiffPct,
    MetricTagId::UsageReasoningTokensDiffPct,
    MetricTagId::UsageDiscrepancyCount,
    // Output-length targeting diagnostics.
    MetricTagId::RequestedOutputSequenceLength,
    MetricTagId::OslMismatchDiffPct,
    MetricTagId::OslMismatchCount,
    MetricTagId::OslMismatchFullLengthCount,
    // NVIDIA telemetry energy and efficiency diagnostics.
    MetricTagId::NvidiaEnergyDelayProduct,
    MetricTagId::NvidiaPerformancePerWatt,
    MetricTagId::NvidiaOutputTpsPerWatt,
    MetricTagId::NvidiaGoodputPerWatt,
    MetricTagId::NvidiaAverageGpuPower,
    MetricTagId::NvidiaTotalGpuEnergy,
    MetricTagId::NvidiaTotalGpuPower,
    MetricTagId::NvidiaEnergyPerTotalToken,
    MetricTagId::NvidiaEnergyPerOutputToken,
    MetricTagId::NvidiaEnergyPerRequest,
    MetricTagId::NvidiaOutputTokensPerJoule,
    MetricTagId::NvidiaEnergyPerUser,
    // AMD telemetry energy and efficiency diagnostics.
    MetricTagId::AmdEnergyDelayProduct,
    MetricTagId::AmdPerformancePerWatt,
    MetricTagId::AmdOutputTpsPerWatt,
    MetricTagId::AmdGoodputPerWatt,
    MetricTagId::AmdAverageGpuPower,
    MetricTagId::AmdTotalGpuEnergy,
    MetricTagId::AmdTotalGpuPower,
    MetricTagId::AmdEnergyPerTotalToken,
    MetricTagId::AmdEnergyPerOutputToken,
    MetricTagId::AmdEnergyPerRequest,
    MetricTagId::AmdOutputTokensPerJoule,
    MetricTagId::AmdEnergyPerUser,
];

/// MLflow metric key base for one report metric name: the `system/`-prefixed
/// spelling for classified diagnostics, the unchanged name otherwise.
fn mlflow_key_base(name: &str) -> Cow<'_, str> {
    match MetricTagId::resolve(name) {
        Some(id) if SYSTEM_METRIC_TAGS.contains(&id) => Cow::Owned(format!("system/{name}")),
        _ => Cow::Borrowed(name),
    }
}

/// Default hard wall-clock budget for primary final-export work.
const DEFAULT_EXPORT_TIMEOUT_SECONDS: u64 = 60;
/// Additional best-effort budget for marking an acquired failed run `KILLED`.
const FAILURE_CLEANUP_TIMEOUT_SECONDS: u64 = 5;
/// The same cleanup budget in the `Clock` timeline's nanoseconds.
const FAILURE_CLEANUP_TIMEOUT_NS: i64 = (FAILURE_CLEANUP_TIMEOUT_SECONDS as i64) * 1_000_000_000;
const TERMINAL_OPEN: u8 = 0;
const TERMINAL_FINISHED: u8 = 1;
const TERMINAL_KILLED: u8 = 2;

/// Per-call MLflow `log-batch` limits (server-enforced): at most 1000 metrics,
/// 100 params, and 100 tags per request. The uploader chunks to stay under them.
const MAX_METRICS_PER_BATCH: usize = 1000;
const MAX_PARAMS_PER_BATCH: usize = 100;
const MAX_TAGS_PER_BATCH: usize = 100;

/// Stable identity for one created MLflow run.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MlflowRunIdentity {
    /// Resolved experiment name.
    pub experiment: String,
    /// Backend-assigned run id.
    pub run_id: String,
    /// Resolved run name.
    pub run_name: String,
    /// Parent run actually accepted by the backend.
    pub parent_run_id: Option<String>,
    /// Backend artifact location associated with this run.
    pub artifact_uri: String,
}

/// One timestamped MLflow metric point.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MlflowMetric {
    key: String,
    value: f64,
    timestamp_ms: u64,
    step: u64,
}

/// Shared native backend client used by live and final export.
#[derive(Clone)]
pub(crate) struct MlflowClient {
    backend: MlflowBackend,
    terminal_intent: Arc<AtomicU8>,
}

#[derive(Clone)]
enum MlflowBackend {
    File { root: PathBuf },
    Rest { base: String },
}

/// Package handle applying every exporter declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct MlflowExporters;

/// Private marker selecting this crate's exporter registrations.
struct MlflowExportersMarker;

impl MlflowExporters {
    /// Apply this crate's exporter registrations to `registry`.
    pub fn apply<R>(
        registry: &mut R,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError>
    where
        R: crate::report::model::exporter::ExporterRegistrySink + Clone,
    {
        crate::report::model::exporter::apply_exporter_bundle::<MlflowExportersMarker, R>(registry)
    }
}

/// The MLflow [`Exporter`] (REST or local FileStore).
pub struct MlflowExporter;

impl Exporter for MlflowExporter {
    fn name(&self) -> &'static str {
        "mlflow"
    }

    fn failure_policy(&self) -> ExporterFailurePolicy {
        ExporterFailurePolicy::Advisory
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.mlflow.enabled && cfg.mlflow.tracking_uri.is_some()
    }

    /// Oracle `MLflowDataExporter` is disabled only when MLflow is off; its
    /// announced line names the local export-metadata file.
    fn announced_files(&self, _report: &dyn ReportView, _cfg: &ExportConfig) -> Vec<FileExport> {
        vec![FileExport::new(
            FileExportOrder::Mlflow,
            metadata::METADATA_FILE_NAME,
        )]
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let mlflow = &cfg.mlflow;
        let tracking_uri = mlflow
            .tracking_uri
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("MLflow tracking URI missing"))?;

        // Resolve one payload for both REST and FileStore backends.
        let plan = ExportPlan::build(report, artifact_dir, mlflow)?;
        finalize_export(tracking_uri, artifact_dir, mlflow, plan)
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::mlflow::MlflowExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "MlflowExporter",
    },
    id: "mlflow",
    emit_order: 1_000,
    register: |registry| {
        registry.register_declared_exporter("mlflow", 1_000, std::sync::Arc::new(MlflowExporter))
    },
});

fn finalize_export(
    tracking_uri: &str,
    artifact_dir: &Path,
    cfg: &MlflowExportConfig,
    plan: ExportPlan,
) -> anyhow::Result<()> {
    use anyhow::Context as _;
    let tracking_uri = tracking_uri.to_string();
    let artifact_dir = artifact_dir.to_path_buf();
    let cfg = cfg.clone();
    let timeout = std::time::Duration::from_secs(
        cfg.export_timeout_seconds
            .unwrap_or(DEFAULT_EXPORT_TIMEOUT_SECONDS),
    );
    let result = std::thread::Builder::new()
        .name("aiperf-mlflow-export".to_owned())
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|error| anyhow::anyhow!("failed to build MLflow runtime: {error}"))?;
            // The final export runs on this dedicated thread outside any
            // run-incarnation clock, so the honest clock here is a fresh
            // wall-clock `RealClock`; every deadline below routes through the
            // `Clock` abstraction and the crate
            // holds no `tokio::time` use that could panic under a sim runtime.
            let clock: Rc<dyn Clock> = RealClock::new();
            let result = runtime.block_on(finalize_conversation(
                &tracking_uri,
                &artifact_dir,
                &cfg,
                plan,
                timeout,
                &clock,
            ));
            runtime.shutdown_timeout(std::time::Duration::ZERO);
            result
        })
        .context("failed to start MLflow export thread")?
        .join()
        .map_err(|_| anyhow::anyhow!("MLflow export thread panicked"))?;
    if let Err(error) = &result {
        tracing::warn!("MLflow export failed: {error:#}");
    }
    result
}

async fn finalize_conversation(
    tracking_uri: &str,
    artifact_dir: &Path,
    cfg: &MlflowExportConfig,
    plan: ExportPlan,
    timeout: std::time::Duration,
    clock: &Rc<dyn Clock>,
) -> anyhow::Result<()> {
    let client = MlflowClient::new(tracking_uri)?;
    let existing = metadata::load(artifact_dir);
    // One absolute deadline on the injected clock's timeline bounds the whole
    // conversation (acquisition + finalize), so both phases share a single
    // budget rather than each taking its own.
    let timeout_ns = i64::try_from(timeout.as_nanos()).unwrap_or(i64::MAX);
    let deadline_ns = clock.now_ns().saturating_add(timeout_ns);
    let acquisition = async {
        let experiment = cfg.experiment.as_deref().unwrap_or("aiperf");
        let reusable = if let Some(metadata) = existing.as_ref().filter(|metadata| {
            metadata.is_compatible(tracking_uri, experiment, cfg.benchmark_id.as_deref())
        }) {
            match client
                .can_reuse(&metadata.identity(), cfg.benchmark_id.as_deref())
                .await
            {
                Ok(true) => Some(metadata),
                Ok(false) => None,
                Err(error) => {
                    tracing::warn!(
                        error = %error,
                        "failed to validate persisted MLflow run; creating a new run"
                    );
                    None
                }
            }
        } else {
            None
        };
        let reused_live_run = reusable.is_some();
        let run = match reusable {
            Some(metadata) => metadata.identity(),
            None => client.create_run(cfg, &plan.run_name).await?,
        };
        Ok::<_, anyhow::Error>((run, reused_live_run))
    };
    let (run, reused_live_run) = match timeout_at(clock, deadline_ns, acquisition).await {
        Ok(result) => result?,
        Err(_) => {
            anyhow::bail!("MLflow export timed out after {}s", timeout.as_secs());
        }
    };

    let result = match timeout_at(
        clock,
        deadline_ns,
        finalize_acquired_run(
            AcquiredFinalExport {
                client: &client,
                run: &run,
                tracking_uri,
                artifact_dir,
                cfg,
                existing,
                reused_live_run,
            },
            plan,
        ),
    )
    .await
    {
        Ok(result) => result,
        Err(_) => Err(anyhow::anyhow!(
            "MLflow export timed out after {}s",
            timeout.as_secs()
        )),
    };
    let (metrics, artifacts) = match result {
        Ok(summary) => summary,
        Err(error) => {
            cleanup_failed_run(&client, &run, clock).await;
            return Err(error);
        }
    };
    finish_run(&client, &run, clock, deadline_ns).await?;
    tracing::debug!(
        run_id = run.run_id,
        reused_live_run,
        metrics,
        artifacts,
        "MLflow run logged"
    );
    Ok(())
}

struct AcquiredFinalExport<'a> {
    client: &'a MlflowClient,
    run: &'a MlflowRunIdentity,
    tracking_uri: &'a str,
    artifact_dir: &'a Path,
    cfg: &'a MlflowExportConfig,
    existing: Option<metadata::MlflowExportMetadata>,
    reused_live_run: bool,
}

async fn finalize_acquired_run(
    acquired: AcquiredFinalExport<'_>,
    plan: ExportPlan,
) -> anyhow::Result<(usize, usize)> {
    let AcquiredFinalExport {
        client,
        run,
        tracking_uri,
        artifact_dir,
        cfg,
        existing,
        reused_live_run,
    } = acquired;
    let timestamp_ms = unix_millis();
    let metrics: Vec<_> = plan
        .metrics
        .iter()
        .map(|(key, value)| MlflowMetric {
            key: key.clone(),
            value: *value,
            timestamp_ms,
            step: 0,
        })
        .collect();
    client
        .log_batch(run, &metrics, &plan.params, &plan.tags)
        .await?;

    let mut uploaded_artifacts = client.upload_artifacts(run, &plan.artifacts).await?;
    let mut final_metadata = existing.filter(|_| reused_live_run).unwrap_or_else(|| {
        let mut metadata = metadata::MlflowExportMetadata::live(
            tracking_uri,
            cfg.benchmark_id.clone(),
            run,
            unix_millis().saturating_mul(1_000_000),
        );
        metadata.live_streaming = false;
        metadata.stream_started_at_ns = None;
        metadata
    });
    final_metadata.experiment = run.experiment.clone();
    final_metadata.run_id = run.run_id.clone();
    final_metadata.run_name = run.run_name.clone();
    final_metadata.parent_run_id = run.parent_run_id.clone();
    final_metadata.artifact_uri = metadata::redact_tracking_uri(&run.artifact_uri);
    final_metadata.exported_at_ns = Some(unix_millis().saturating_mul(1_000_000));
    final_metadata.metric_keys = plan.metrics.keys().cloned().collect();
    final_metadata.param_keys = plan.params.keys().cloned().collect();
    final_metadata.tag_keys = plan.tags.keys().cloned().collect();
    final_metadata.reused_live_run = reused_live_run;

    let metadata_destination = format!("exports/{}", metadata::METADATA_FILE_NAME);
    final_metadata.uploaded_artifacts = uploaded_artifacts.clone();
    final_metadata
        .uploaded_artifacts
        .push(metadata_destination.clone());
    metadata::write_atomic(artifact_dir, &final_metadata)?;
    let metadata_artifact = ResolvedArtifact {
        source: metadata::metadata_path(artifact_dir),
        artifact_path: "exports".to_string(),
        file_name: metadata::METADATA_FILE_NAME.to_string(),
    };
    let metadata_upload_result = client
        .upload_artifacts(run, std::slice::from_ref(&metadata_artifact))
        .await;
    let mut metadata_upload_error = None;
    match metadata_upload_result {
        Ok(metadata_uploaded) if !metadata_uploaded.is_empty() => {
            uploaded_artifacts.extend(metadata_uploaded);
        }
        Ok(_) => {
            final_metadata
                .uploaded_artifacts
                .retain(|path| path != &metadata_destination);
            metadata::write_atomic(artifact_dir, &final_metadata)?;
        }
        Err(error) => {
            final_metadata
                .uploaded_artifacts
                .retain(|path| path != &metadata_destination);
            if let Err(rewrite_error) = metadata::write_atomic(artifact_dir, &final_metadata) {
                metadata_upload_error = Some(anyhow::anyhow!(
                    "MLflow metadata upload failed: {error:#}; failed to rewrite local metadata: {rewrite_error:#}"
                ));
            } else {
                metadata_upload_error =
                    Some(error.context("failed to upload finalized MLflow metadata"));
            }
        }
    }

    if let Some(error) = metadata_upload_error {
        return Err(error);
    }
    Ok((plan.metrics.len(), uploaded_artifacts.len()))
}

async fn cleanup_failed_run(client: &MlflowClient, run: &MlflowRunIdentity, clock: &Rc<dyn Clock>) {
    let deadline_ns = clock.now_ns().saturating_add(FAILURE_CLEANUP_TIMEOUT_NS);
    cleanup_failed_run_until(client, run, clock, deadline_ns).await;
}

async fn cleanup_failed_run_until(
    client: &MlflowClient,
    run: &MlflowRunIdentity,
    clock: &Rc<dyn Clock>,
    deadline_ns: i64,
) {
    client.request_terminal("KILLED");
    match timeout_at(clock, deadline_ns, client.terminate(run, "KILLED")).await {
        Ok(Ok(())) => {}
        Ok(Err(error)) => {
            tracing::warn!(
                error = %error,
                run_id = run.run_id,
                "failed to mark MLflow run KILLED after final export failure"
            );
        }
        Err(_) => {
            tracing::warn!(
                run_id = run.run_id,
                timeout_seconds = FAILURE_CLEANUP_TIMEOUT_SECONDS,
                "timed out marking MLflow run KILLED after final export failure"
            );
        }
    }
}

async fn finish_run(
    client: &MlflowClient,
    run: &MlflowRunIdentity,
    clock: &Rc<dyn Clock>,
    deadline_ns: i64,
) -> anyhow::Result<()> {
    let termination = client.terminate(run, "FINISHED");
    tokio::pin!(termination);
    match timeout_at(clock, deadline_ns, &mut termination).await {
        Ok(Ok(())) => Ok(()),
        Ok(Err(error)) => {
            cleanup_failed_run(client, run, clock).await;
            Err(error)
        }
        Err(_) => {
            let error = anyhow::anyhow!("MLflow export timed out before FINISHED was acknowledged");
            client.request_terminal("KILLED");
            let cleanup_deadline_ns = clock.now_ns().saturating_add(FAILURE_CLEANUP_TIMEOUT_NS);
            match timeout_at(clock, cleanup_deadline_ns, &mut termination).await {
                Ok(_) => cleanup_failed_run_until(client, run, clock, cleanup_deadline_ns).await,
                Err(_) => {
                    tracing::warn!(
                        run_id = run.run_id,
                        "MLflow FINISHED update remained in flight; remote terminal status is uncertain"
                    );
                }
            }
            Err(error)
        }
    }
}

/// The fully-resolved set of things to log, independent of the backend.
#[derive(Clone)]
struct ExportPlan {
    /// Ordered metric payload.
    metrics: BTreeMap<String, f64>,
    /// Ordered `key -> value` parameter payload.
    params: BTreeMap<String, String>,
    /// Ordered tag payload.
    tags: BTreeMap<String, String>,
    /// Resolved run name (never a server-generated placeholder).
    run_name: String,
    /// Artifact files to upload, each with its resolved MLflow artifact subpath.
    artifacts: Vec<ResolvedArtifact>,
}

/// One artifact file paired with the MLflow artifact directory it lands in.
#[derive(Clone)]
struct ResolvedArtifact {
    /// Absolute source path under the run artifact directory.
    source: PathBuf,
    /// Destination artifact subdirectory (`""`, `plots`, `exports`, or nested).
    artifact_path: String,
    /// Basename recorded under `artifact_path`.
    file_name: String,
}

impl ResolvedArtifact {
    fn destination(&self) -> String {
        if self.artifact_path.is_empty() {
            self.file_name.clone()
        } else {
            format!(
                "{}/{}",
                self.artifact_path.trim_matches('/'),
                self.file_name
            )
        }
    }
}

impl MlflowClient {
    fn new(tracking_uri: &str) -> anyhow::Result<Self> {
        let backend = if let Some(root) = file_store_root(tracking_uri) {
            MlflowBackend::File { root }
        } else if tracking_uri.starts_with("http://") || tracking_uri.starts_with("https://") {
            MlflowBackend::Rest {
                base: tracking_uri.trim_end_matches('/').to_string(),
            }
        } else {
            let tracking_uri = metadata::redact_tracking_uri(tracking_uri);
            anyhow::bail!(
                "unsupported MLflow tracking URI scheme (expected file://, http://, or https://): {tracking_uri}"
            );
        };
        Ok(Self {
            backend,
            terminal_intent: Arc::new(AtomicU8::new(TERMINAL_OPEN)),
        })
    }

    async fn create_run(
        &self,
        cfg: &MlflowExportConfig,
        run_name: &str,
    ) -> anyhow::Result<MlflowRunIdentity> {
        let experiment = cfg.experiment.as_deref().unwrap_or("aiperf");
        match &self.backend {
            MlflowBackend::File { root } => {
                let root = root.clone();
                let cfg = cfg.clone();
                let experiment = experiment.to_string();
                let run_name = run_name.to_string();
                run_file_store(move || file_store::create_run(&root, &cfg, &experiment, &run_name))
                    .await
            }
            MlflowBackend::Rest { base } => {
                let experiment_id = rest::resolve_experiment(base, experiment).await?;
                match rest::create_run(
                    base,
                    &experiment_id,
                    experiment,
                    run_name,
                    cfg.parent_run_id.as_deref(),
                    &cfg.tags,
                    cfg.benchmark_id.as_deref(),
                )
                .await
                {
                    Ok(identity) => Ok(identity),
                    Err(error)
                        if cfg.parent_run_id.is_some()
                            && error.to_string().contains("RESOURCE_DOES_NOT_EXIST") =>
                    {
                        tracing::warn!(
                            parent_run_id = cfg.parent_run_id.as_deref(),
                            "MLflow parent run was not found; creating a root run instead"
                        );
                        rest::create_run(
                            base,
                            &experiment_id,
                            experiment,
                            run_name,
                            None,
                            &cfg.tags,
                            cfg.benchmark_id.as_deref(),
                        )
                        .await
                    }
                    Err(error) => Err(error),
                }
            }
        }
    }

    async fn log_batch(
        &self,
        run: &MlflowRunIdentity,
        metrics: &[MlflowMetric],
        params: &BTreeMap<String, String>,
        tags: &BTreeMap<String, String>,
    ) -> anyhow::Result<()> {
        match &self.backend {
            MlflowBackend::File { root } => {
                let root = root.clone();
                let run = run.clone();
                let metrics = metrics.to_vec();
                let params = params.clone();
                let tags = tags.clone();
                run_file_store(move || file_store::log_batch(&root, &run, &metrics, &params, &tags))
                    .await
            }
            MlflowBackend::Rest { base } => {
                rest::log_batch(base, &run.run_id, metrics, params, tags).await
            }
        }
    }

    async fn upload_artifacts(
        &self,
        run: &MlflowRunIdentity,
        artifacts: &[ResolvedArtifact],
    ) -> anyhow::Result<Vec<String>> {
        match &self.backend {
            MlflowBackend::File { root } => {
                let root = root.clone();
                let run = run.clone();
                let artifacts = artifacts.to_vec();
                run_file_store(move || file_store::copy_artifacts(&root, &run, &artifacts)).await
            }
            MlflowBackend::Rest { base } => rest::upload_artifacts(base, run, artifacts).await,
        }
    }

    async fn terminate(&self, run: &MlflowRunIdentity, status: &'static str) -> anyhow::Result<()> {
        self.request_terminal(status);
        match &self.backend {
            MlflowBackend::File { root } => {
                let root = root.clone();
                let run = run.clone();
                let terminal_intent = self.terminal_intent.clone();
                run_file_store(move || file_store::terminate_run(&root, &run, &terminal_intent))
                    .await
            }
            MlflowBackend::Rest { base } => {
                let status = terminal_status(self.terminal_intent.load(Ordering::Acquire));
                rest::terminate_run(base, &run.run_id, status).await
            }
        }
    }

    fn request_terminal(&self, status: &'static str) {
        let requested = match status {
            "KILLED" => TERMINAL_KILLED,
            "FINISHED" => TERMINAL_FINISHED,
            _ => TERMINAL_OPEN,
        };
        let _ = self
            .terminal_intent
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                Some(current.max(requested))
            });
    }

    async fn can_reuse(
        &self,
        run: &MlflowRunIdentity,
        benchmark_id: Option<&str>,
    ) -> anyhow::Result<bool> {
        match &self.backend {
            MlflowBackend::File { root } => {
                let root = root.clone();
                let run = run.clone();
                let benchmark_id = benchmark_id.map(str::to_string);
                run_file_store(move || {
                    file_store::validate_run(&root, &run, benchmark_id.as_deref())
                })
                .await
            }
            MlflowBackend::Rest { base } => rest::validate_run(base, run, benchmark_id).await,
        }
    }
}

fn terminal_status(intent: u8) -> &'static str {
    match intent {
        TERMINAL_KILLED => "KILLED",
        TERMINAL_FINISHED => "FINISHED",
        _ => "RUNNING",
    }
}

async fn run_file_store<T, F>(operation: F) -> anyhow::Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> anyhow::Result<T> + Send + 'static,
{
    tokio::task::spawn_blocking(operation)
        .await
        .map_err(|error| anyhow::anyhow!("MLflow FileStore worker failed: {error}"))?
}

impl ExportPlan {
    fn build(
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &MlflowExportConfig,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            metrics: build_metric_payload(report, cfg)?,
            params: cfg.params.clone(),
            tags: build_tag_payload(report, cfg),
            run_name: resolve_run_name(cfg),
            artifacts: collect_artifacts(artifact_dir, cfg),
        })
    }
}

/// Resolve the run name from the configured name, benchmark id, or current epoch.
fn resolve_run_name(cfg: &MlflowExportConfig) -> String {
    if let Some(name) = cfg.run_name.as_deref()
        && !name.is_empty()
    {
        return name.to_string();
    }
    derive_default_run_name(cfg.benchmark_id.as_deref())
}

fn derive_default_run_name(benchmark_id: Option<&str>) -> String {
    default_run_name(benchmark_id, || format!("aiperf-{}", unix_seconds()))
}

/// MLflow metric payload under construction: the values plus the source that
/// produced each key. The reserved `aiperf.*` bookkeeping keys are inserted
/// first (source "benchmark bookkeeping", mirroring upstream), and every
/// subsequent insert rejects a duplicate key after namespace normalization and
/// stat suffixing — whatever its source order — with an error naming both
/// sources (upstream 31a80897).
#[derive(Default)]
struct MetricPayload {
    values: BTreeMap<String, f64>,
    sources: BTreeMap<String, String>,
}

impl MetricPayload {
    fn insert(&mut self, key: String, value: f64, source: &str) -> anyhow::Result<()> {
        if let Some(previous) = self.sources.get(&key) {
            anyhow::bail!(
                "Duplicate MLflow metric key '{key}' after namespace normalization from '{previous}' and '{source}'."
            );
        }
        self.values.insert(key.clone(), value);
        self.sources.insert(key, source.to_string());
        Ok(())
    }
}

/// Emit a bare metric tag for the representative value and `tag.stat` for other
/// selected finite stats, with classified diagnostics grouped under the
/// `system/` namespace. Duplicate output keys after normalization and stat
/// suffixing are an export error, so a report can never silently overwrite a
/// bookkeeping or another metric's value.
fn build_metric_payload(
    report: &dyn ReportView,
    cfg: &MlflowExportConfig,
) -> anyhow::Result<BTreeMap<String, f64>> {
    let mut payload = MetricPayload::default();

    // `completed_request_count` supplies the synthetic completed-request
    // metric: the authoritative profiling-phase count of successful plus
    // errored requests (Python `ProfileResults.completed`, afab9d1c). The
    // metrics engine derives it per phase and marks it Absent only for a
    // genuinely empty phase, and the report drops Absent metrics entirely —
    // so the key is missing from the report map exactly when no profiling
    // request completed, the one case exported as an explicit `0.0`. Any
    // present value is the phase's exact record count, including error-only
    // and cancelled-partial runs. Never source this from the success-only
    // `request_count`, warmup rows, or the planned request total.
    let completed = report
        .metrics()
        .get("completed_request_count")
        .and_then(representative_value)
        .unwrap_or(0.0);
    payload.insert(
        "aiperf.completed_requests".to_string(),
        completed,
        "benchmark bookkeeping",
    )?;
    // Total expected requests comes from export configuration.
    if let Some(total) = cfg.total_expected_requests
        && total.is_finite()
    {
        payload.insert(
            "aiperf.total_expected_requests".to_string(),
            total,
            "benchmark bookkeeping",
        )?;
    }

    for (name, entry) in report.metrics() {
        match summary_series(&entry.series) {
            SummarySeries::Selected(series) => {
                push_stat_fields(&mut payload, &mlflow_key_base(name), name, &series.stats)?
            }
            SummarySeries::Empty => {}
            SummarySeries::NoAggregate => tracing::debug!(
                metric = %name,
                reason = "no_aggregate",
                "skipping exporter metric without a unique summary series"
            ),
            SummarySeries::Ambiguous => tracing::debug!(
                metric = %name,
                reason = "ambiguous",
                "skipping exporter metric without a unique summary series"
            ),
        };
    }
    // The oracle's `accuracy.*` rows reach `ProfileResults.records` from a
    // dedicated channel, so `_build_metric_payload` logs them like any other
    // record. Read them from the same owner the summary renderers use rather
    // than from the report's metric map, where a retired catalog flag would
    // drop `accuracy.unparsed`.
    for (name, stats) in aiperf_core::model::report::accuracy_rows::accuracy_metric_rows(report) {
        push_stat_fields(&mut payload, &mlflow_key_base(&name), &name, &stats)?;
    }
    Ok(payload.values)
}

/// Emit selected finite stats using a bare tag for the representative value and
/// `tag.stat` otherwise. The four report-stat variants are matched once in the
/// shared [`flatten_report_stats`]; this only maps the flat fields to the
/// MLflow key layout. `tag` is the (possibly `system/`-prefixed) MLflow key
/// base and `source` the original report metric name, so a duplicate-key error
/// labels keys as `{source}.{field}`.
fn push_stat_fields(
    payload: &mut MetricPayload,
    tag: &str,
    source: &str,
    stats: &ReportStats,
) -> anyhow::Result<()> {
    let canonical: CanonicalReportStats<'_> = flatten_report_stats(stats);
    if let Some(avg) = canonical.avg {
        put(payload, tag, source, None, avg)?;
    }
    if let Some(min) = canonical.min {
        put(payload, tag, source, Some("min"), min)?;
    }
    if let Some(max) = canonical.max {
        put(payload, tag, source, Some("max"), max)?;
    }
    if let Some(std) = canonical.std {
        put(payload, tag, source, Some("std"), std)?;
    }
    if let Some(sum) = canonical.sum {
        put(payload, tag, source, Some("sum"), sum)?;
    }
    if let Some(count) = canonical.count {
        payload.insert(
            format!("{tag}.count"),
            count as f64,
            &format!("{source}.count"),
        )?;
    }
    for stat in PERCENTILE_STAT_KEYS {
        if let Some(value) = canonical.percentiles.get(*stat) {
            put(payload, tag, source, Some(stat), *value)?;
        }
    }
    Ok(())
}

/// Insert a finite stat under the bare tag or `tag.field`; omit non-finite values.
fn put(
    payload: &mut MetricPayload,
    tag: &str,
    source: &str,
    field: Option<&str>,
    value: ReportValue,
) -> anyhow::Result<()> {
    if let Some(value) = finite(value) {
        let (key, field) = match field {
            None => (tag.to_string(), "avg"),
            Some(field) => (format!("{tag}.{field}"), field),
        };
        payload.insert(key, value, &format!("{source}.{field}"))?;
    }
    Ok(())
}

/// The single representative value of a metric's selected summary series
/// (the variant's `avg`, `value`, or `total` field), used for
/// `aiperf.completed_requests`.
fn representative_value(entry: &MetricEntry) -> Option<f64> {
    let SummarySeries::Selected(series) = summary_series(&entry.series) else {
        return None;
    };
    let canonical: CanonicalReportStats<'_> = flatten_report_stats(&series.stats);
    canonical.avg.and_then(finite)
}

fn finite(value: ReportValue) -> Option<f64> {
    finite_guarded(value)
}

/// Build version, cancellation, benchmark, and user tags; user tags may override.
fn build_tag_payload(
    report: &dyn ReportView,
    cfg: &MlflowExportConfig,
) -> BTreeMap<String, String> {
    let mut tags = BTreeMap::new();
    let aiperf_version = cfg
        .aiperf_version
        .clone()
        .unwrap_or_else(|| report.aiperf_version().to_owned());
    tags.insert("aiperf.version".to_string(), aiperf_version);
    tags.insert(
        "aiperf.was_cancelled".to_string(),
        report.run_summary().was_cancelled.to_string(),
    );
    if let Some(id) = cfg.benchmark_id.as_deref()
        && !id.is_empty()
    {
        tags.insert("benchmark_id".to_string(), id.to_string());
    }
    for (key, value) in &cfg.tags {
        tags.insert(key.clone(), value.clone());
    }
    tags
}

/// Enumerate matching artifact files, deduplicate and sort them, and assign each
/// to its MLflow artifact subpath.
/// Path safety: a file whose canonical path escapes `artifact_dir` is excluded,
/// so a glob cannot reach a file outside the run's artifact tree.
fn collect_artifacts(artifact_dir: &Path, cfg: &MlflowExportConfig) -> Vec<ResolvedArtifact> {
    let globs = resolved_globs(cfg);
    let dir_canon = artifact_dir.canonicalize().ok();
    let mut seen = std::collections::BTreeSet::new();
    let mut relatives: Vec<PathBuf> = Vec::new();
    let mut files = Vec::new();
    walk_files(artifact_dir, artifact_dir, &mut files);
    files.sort();
    for (abs, rel) in files {
        let rel_posix = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        // Exclude the runtime's reserved scratch leaves even with custom globs.
        // This filename rule also excludes authored collisions; it is not an
        // authenticity boundary against same-privilege hardlink/rename aliases.
        let is_selected_scratch =
            rel.file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| {
                    name.starts_with(".aiperf_selected_outputs.") && name.ends_with(".tmp")
                });
        // Do not upload stale MLflow metadata from an earlier trial.
        if rel_posix == "mlflow_export.json" || is_selected_scratch {
            continue;
        }
        if !globs.iter().any(|pattern| glob_match(pattern, &rel_posix)) {
            continue;
        }
        if let (Some(dir_canon), Ok(abs_canon)) = (&dir_canon, abs.canonicalize())
            && !abs_canon.starts_with(dir_canon)
        {
            continue;
        }
        if !seen.insert(rel_posix.clone()) {
            continue;
        }
        relatives.push(rel);
    }

    relatives
        .into_iter()
        .map(|rel| {
            let source = artifact_dir.join(&rel);
            let file_name = rel
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            ResolvedArtifact {
                artifact_path: resolve_artifact_path(&rel),
                file_name,
                source,
            }
        })
        .collect()
}

/// Suffixes routed to the `plots` artifact subtree.
const PLOT_SUFFIXES: &[&str] = &["png", "jpg", "jpeg", "svg", "gif", "webp", "html"];

/// Route plots and exports while removing a duplicated leading base segment.
fn resolve_artifact_path(relative: &Path) -> String {
    let is_plot = relative
        .extension()
        .map(|ext| PLOT_SUFFIXES.contains(&ext.to_string_lossy().to_lowercase().as_str()))
        .unwrap_or(false);
    let base = if is_plot { "plots" } else { "exports" };

    let mut parts: Vec<String> = relative
        .parent()
        .map(|parent| {
            parent
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect()
        })
        .unwrap_or_default();
    if parts.first().map(String::as_str) == Some(base) {
        parts.remove(0);
    }
    if parts.is_empty() {
        base.to_string()
    } else {
        format!("{base}/{}", parts.join("/"))
    }
}

fn resolved_globs(cfg: &MlflowExportConfig) -> Vec<String> {
    if cfg.artifact_globs.is_empty() {
        // Built-in artifact selection.
        [
            "*.json",
            "*.csv",
            "*.tsv",
            "*.jsonl",
            "*.parquet",
            "*_timeslices.*",
            "**/*.png",
            "**/*.jpg",
            "**/*.jpeg",
            "**/*.svg",
            "**/*.html",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect()
    } else {
        cfg.artifact_globs.clone()
    }
}

/// Recursively collect `(absolute, relative-to-root)` file paths under `dir`.
fn walk_files(root: &Path, dir: &Path, out: &mut Vec<(PathBuf, PathBuf)>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(error) => {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(directory = %dir.display(), %error, "failed to list MLflow artifact directory");
            }
            return;
        }
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                tracing::warn!(directory = %dir.display(), %error, "failed to read MLflow artifact directory entry");
                continue;
            }
        };
        let path = entry.path();
        if path.is_dir() {
            if entry
                .file_name()
                .to_string_lossy()
                .starts_with(".aiperf-server-metrics-")
            {
                continue;
            }
            walk_files(root, &path, out);
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(root)
        {
            out.push((path.clone(), rel.to_path_buf()));
        }
    }
}

/// Minimal glob matcher over a `/`-separated relative path. Supports `**`
/// (any run of path segments), `*` (any run within a segment), `?` (one
/// non-`/` char), and literal chars — enough for the MLflow default globs.
fn glob_match(pattern: &str, path: &str) -> bool {
    let pat: Vec<&str> = pattern.split('/').collect();
    let text: Vec<&str> = path.split('/').collect();
    segment_match(&pat, &text)
}

fn segment_match(pat: &[&str], text: &[&str]) -> bool {
    match pat.first() {
        None => text.is_empty(),
        Some(&"**") => {
            // `**` matches zero or more leading segments.
            (0..=text.len()).any(|skip| segment_match(&pat[1..], &text[skip..]))
        }
        Some(seg) => {
            if let Some(first) = text.first() {
                wildcard_match(seg, first) && segment_match(&pat[1..], &text[1..])
            } else {
                false
            }
        }
    }
}

/// Single-segment wildcard match with `*` and `?` (no `/`).
fn wildcard_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    wildcard_rec(&p, &t)
}

fn wildcard_rec(p: &[char], t: &[char]) -> bool {
    match p.first() {
        None => t.is_empty(),
        Some('*') => (0..=t.len()).any(|skip| wildcard_rec(&p[1..], &t[skip..])),
        Some('?') => !t.is_empty() && wildcard_rec(&p[1..], &t[1..]),
        Some(&c) => t.first() == Some(&c) && wildcard_rec(&p[1..], &t[1..]),
    }
}

fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Interpret a `file://` tracking URI as a local FileStore root path.
fn file_store_root(tracking_uri: &str) -> Option<PathBuf> {
    let rest = tracking_uri.strip_prefix("file://")?;
    // `file:///abs/path` -> `/abs/path`; a `localhost` authority is tolerated.
    let path = rest.strip_prefix("localhost").unwrap_or(rest);
    Some(PathBuf::from(path))
}

mod rest {
    use super::{
        MAX_METRICS_PER_BATCH, MAX_PARAMS_PER_BATCH, MAX_TAGS_PER_BATCH, MlflowMetric,
        MlflowRunIdentity, ResolvedArtifact, unix_millis,
    };
    use std::collections::BTreeMap;
    use std::time::Duration;

    use anyhow::Context as _;
    use hyper::Method;

    pub(super) async fn resolve_experiment(base: &str, name: &str) -> anyhow::Result<String> {
        // Look up the experiment first. `get-by-name` is a GET in the MLflow REST
        // API (POST returns 405), with the name passed as a query parameter.
        if let Some(id) = get_experiment_by_name(base, name).await? {
            return Ok(id);
        }
        // Not found: create it.
        let url = format!("{base}/api/2.0/mlflow/experiments/create");
        let body = serde_json::json!({ "name": name });
        let (status, bytes) = send_json(Method::POST, &url, body.to_string().into_bytes()).await?;
        if status == 200 {
            let value: serde_json::Value = serde_json::from_slice(&bytes)?;
            return value
                .get("experiment_id")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .ok_or_else(|| anyhow::anyhow!("MLflow create-experiment response missing id"));
        }
        // A concurrent create losing the race (or a name registered between the
        // lookup and the create) surfaces as RESOURCE_ALREADY_EXISTS; re-fetch.
        if let Some(id) = get_experiment_by_name(base, name).await? {
            return Ok(id);
        }
        anyhow::bail!(
            "MLflow create-experiment failed (HTTP {status}): {}",
            String::from_utf8_lossy(&bytes)
        )
    }

    /// GET `experiments/get-by-name`, returning the experiment id when it exists.
    /// A non-200 (e.g. 404 RESOURCE_DOES_NOT_EXIST) maps to `None` so the caller
    /// creates it.
    async fn get_experiment_by_name(base: &str, name: &str) -> anyhow::Result<Option<String>> {
        let encoded: String = url::form_urlencoded::byte_serialize(name.as_bytes()).collect();
        let url =
            format!("{base}/api/2.0/mlflow/experiments/get-by-name?experiment_name={encoded}");
        let (status, bytes) = send_json(Method::GET, &url, Vec::new()).await?;
        if status != 200 {
            return Ok(None);
        }
        let value: serde_json::Value = serde_json::from_slice(&bytes)?;
        Ok(value
            .get("experiment")
            .and_then(|e| e.get("experiment_id"))
            .and_then(|v| v.as_str())
            .map(str::to_string))
    }

    pub(super) async fn validate_run(
        base: &str,
        expected: &MlflowRunIdentity,
        expected_benchmark_id: Option<&str>,
    ) -> anyhow::Result<bool> {
        let Some(experiment_id) = get_experiment_by_name(base, &expected.experiment).await? else {
            return Ok(false);
        };
        let encoded: String =
            url::form_urlencoded::byte_serialize(expected.run_id.as_bytes()).collect();
        let url = format!("{base}/api/2.0/mlflow/runs/get?run_id={encoded}");
        let (status, bytes) = send_json(Method::GET, &url, Vec::new()).await?;
        if status != 200 {
            return Ok(false);
        }
        let value: serde_json::Value = serde_json::from_slice(&bytes)?;
        let Some(info) = value.get("run").and_then(|run| run.get("info")) else {
            return Ok(false);
        };
        let tags = value
            .get("run")
            .and_then(|run| run.get("data"))
            .and_then(|data| data.get("tags"))
            .and_then(serde_json::Value::as_array);
        let tag_value = |key: &str| {
            tags.and_then(|tags| {
                tags.iter().find_map(|tag| {
                    (tag.get("key").and_then(serde_json::Value::as_str) == Some(key))
                        .then(|| tag.get("value").and_then(serde_json::Value::as_str))
                        .flatten()
                })
            })
        };
        let parent_run_id = tag_value("mlflow.parentRunId");
        let benchmark_id = tag_value("benchmark_id");
        Ok(
            info.get("run_id").and_then(serde_json::Value::as_str)
                == Some(expected.run_id.as_str())
                && info
                    .get("experiment_id")
                    .and_then(serde_json::Value::as_str)
                    == Some(experiment_id.as_str())
                && info.get("run_name").and_then(serde_json::Value::as_str)
                    == Some(expected.run_name.as_str())
                && info
                    .get("artifact_uri")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|artifact_uri| {
                        super::metadata::artifact_uri_matches(artifact_uri, &expected.artifact_uri)
                    })
                && parent_run_id == expected.parent_run_id.as_deref()
                && benchmark_id == expected_benchmark_id,
        )
    }

    pub(super) async fn create_run(
        base: &str,
        experiment_id: &str,
        experiment: &str,
        run_name: &str,
        parent_run_id: Option<&str>,
        user_tags: &BTreeMap<String, String>,
        benchmark_id: Option<&str>,
    ) -> anyhow::Result<MlflowRunIdentity> {
        let mut tags = vec![serde_json::json!({ "key": "mlflow.runName", "value": run_name })];
        if let Some(parent) = parent_run_id {
            // MLflow encodes the parent linkage as a run tag.
            tags.push(serde_json::json!({ "key": "mlflow.parentRunId", "value": parent }));
        }
        if let Some(benchmark_id) = benchmark_id {
            tags.push(serde_json::json!({ "key": "benchmark_id", "value": benchmark_id }));
        }
        tags.extend(
            user_tags
                .iter()
                .map(|(key, value)| serde_json::json!({ "key": key, "value": value })),
        );
        let url = format!("{base}/api/2.0/mlflow/runs/create");
        let body = serde_json::json!({
            "experiment_id": experiment_id,
            "start_time": unix_millis(),
            "run_name": run_name,
            "tags": tags,
        });
        let (status, bytes) = send_json(Method::POST, &url, body.to_string().into_bytes()).await?;
        if status != 200 {
            anyhow::bail!(
                "MLflow create-run failed (HTTP {status}): {}",
                String::from_utf8_lossy(&bytes)
            );
        }
        let value: serde_json::Value = serde_json::from_slice(&bytes)?;
        let info = value
            .get("run")
            .and_then(|r| r.get("info"))
            .ok_or_else(|| anyhow::anyhow!("MLflow create-run response missing run.info"))?;
        let run_id = info
            .get("run_id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow::anyhow!("MLflow create-run response missing run_id"))?
            .to_string();
        let artifact_uri = info
            .get("artifact_uri")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string();
        Ok(MlflowRunIdentity {
            experiment: experiment.to_string(),
            run_id,
            run_name: run_name.to_string(),
            parent_run_id: parent_run_id.map(str::to_string),
            artifact_uri,
        })
    }

    pub(super) async fn log_batch(
        base: &str,
        run_id: &str,
        metrics: &[MlflowMetric],
        params: &BTreeMap<String, String>,
        tags: &BTreeMap<String, String>,
    ) -> anyhow::Result<()> {
        let metrics: Vec<serde_json::Value> = metrics
            .iter()
            .map(|metric| {
                serde_json::json!({
                    "key": metric.key,
                    "value": metric.value,
                    "timestamp": metric.timestamp_ms,
                    "step": metric.step,
                })
            })
            .collect();
        let params: Vec<serde_json::Value> = params
            .iter()
            .map(|(key, value)| serde_json::json!({ "key": key, "value": value }))
            .collect();
        let tags: Vec<serde_json::Value> = tags
            .iter()
            .map(|(key, value)| serde_json::json!({ "key": key, "value": value }))
            .collect();

        for chunk in metrics.chunks(MAX_METRICS_PER_BATCH) {
            send_log_batch(base, run_id, chunk, &[], &[]).await?;
        }
        for chunk in params.chunks(MAX_PARAMS_PER_BATCH) {
            send_log_batch(base, run_id, &[], chunk, &[]).await?;
        }
        for chunk in tags.chunks(MAX_TAGS_PER_BATCH) {
            send_log_batch(base, run_id, &[], &[], chunk).await?;
        }
        Ok(())
    }

    async fn send_log_batch(
        base: &str,
        run_id: &str,
        metrics: &[serde_json::Value],
        params: &[serde_json::Value],
        tags: &[serde_json::Value],
    ) -> anyhow::Result<()> {
        if metrics.is_empty() && params.is_empty() && tags.is_empty() {
            return Ok(());
        }
        let url = format!("{base}/api/2.0/mlflow/runs/log-batch");
        let body = serde_json::json!({
            "run_id": run_id,
            "metrics": metrics,
            "params": params,
            "tags": tags,
        });
        let (status, bytes) = send_json(Method::POST, &url, body.to_string().into_bytes()).await?;
        if status != 200 {
            anyhow::bail!(
                "MLflow log-batch failed (HTTP {status}): {}",
                String::from_utf8_lossy(&bytes)
            );
        }
        Ok(())
    }

    /// Upload artifacts through the `mlflow-artifacts` proxy when the run's
    /// artifact store is proxied. Other backends (S3/GCS/local server disk) are
    /// not reachable over the tracking REST API, so upload is skipped with a
    /// warning rather than failing the run.
    pub(super) async fn upload_artifacts(
        base: &str,
        run: &MlflowRunIdentity,
        artifacts: &[ResolvedArtifact],
    ) -> anyhow::Result<Vec<String>> {
        if artifacts.is_empty() {
            return Ok(Vec::new());
        }
        let Some(prefix) = run.artifact_uri.strip_prefix("mlflow-artifacts:") else {
            let artifact_uri = super::metadata::redact_tracking_uri(&run.artifact_uri);
            tracing::warn!(
                artifact_uri,
                "MLflow artifact store is not the mlflow-artifacts proxy; skipping artifact upload"
            );
            return Ok(Vec::new());
        };
        // `mlflow-artifacts:/<path>` -> proxy path `<path>`.
        let base_path = prefix.trim_start_matches('/').trim_end_matches('/');
        let mut uploaded = Vec::new();
        for artifact in artifacts {
            let dest = join_artifact_dest(base_path, &artifact.artifact_path, &artifact.file_name);
            let url = format!("{base}/api/2.0/mlflow-artifacts/artifacts/{dest}");
            let bytes = std::fs::read(&artifact.source).with_context(|| {
                format!(
                    "failed to read artifact for MLflow upload: {}",
                    artifact.source.display()
                )
            })?;
            let (status, body) = send_bytes(Method::PUT, &url, bytes).await?;
            if status != 200 {
                anyhow::bail!(
                    "MLflow artifact upload failed for {dest} (HTTP {status}): {}",
                    String::from_utf8_lossy(&body)
                );
            }
            uploaded.push(artifact.destination());
        }
        Ok(uploaded)
    }

    fn join_artifact_dest(base_path: &str, artifact_path: &str, file_name: &str) -> String {
        let mut parts: Vec<&str> = Vec::new();
        for segment in [base_path, artifact_path] {
            let segment = segment.trim_matches('/');
            if !segment.is_empty() {
                parts.push(segment);
            }
        }
        parts.push(file_name);
        parts.join("/")
    }

    pub(super) async fn terminate_run(
        base: &str,
        run_id: &str,
        status: &'static str,
    ) -> anyhow::Result<()> {
        let url = format!("{base}/api/2.0/mlflow/runs/update");
        let body = serde_json::json!({
            "run_id": run_id,
            "status": status,
            "end_time": unix_millis(),
        });
        let (status, bytes) = send_json(Method::POST, &url, body.to_string().into_bytes()).await?;
        if status != 200 {
            anyhow::bail!(
                "MLflow update-run failed (HTTP {status}): {}",
                String::from_utf8_lossy(&bytes)
            );
        }
        Ok(())
    }

    async fn send_json(method: Method, url: &str, body: Vec<u8>) -> anyhow::Result<(u16, Vec<u8>)> {
        send_request(method, url, body, "application/json").await
    }

    async fn send_bytes(
        method: Method,
        url: &str,
        body: Vec<u8>,
    ) -> anyhow::Result<(u16, Vec<u8>)> {
        send_request(method, url, body, "application/octet-stream").await
    }

    /// One request/response over a fresh connection, run inside `upload`'s
    /// single aggregate timeout. `http://` uses plain TCP; `https://` layers
    /// tokio-rustls with webpki roots and aws-lc-rs, both inside the shared
    /// `aiperf_core::transport_sdk` one-shot HTTP client.
    async fn send_request(
        method: Method,
        url: &str,
        body: Vec<u8>,
        content_type: &str,
    ) -> anyhow::Result<(u16, Vec<u8>)> {
        use aiperf_core::transport_sdk::one_shot_http::{
            BodyReadPolicy, ConnectionDriverPolicy, OneShotHttpError, OneShotHttpRequest, send_http,
        };

        let request = OneShotHttpRequest {
            method,
            url: url.to_string(),
            headers: vec![(
                hyper::header::CONTENT_TYPE.to_string(),
                content_type.to_string(),
            )],
            body,
            timeout: Duration::ZERO,
            allow_https: true,
            connection_driver_policy: ConnectionDriverPolicy::AbortAfterResponse,
            on_body_read_error: BodyReadPolicy::Propagate,
        };

        let safe_url = super::metadata::redact_tracking_uri(url);
        let response = send_http(request).await.map_err(|error| match error {
            OneShotHttpError::UrlParse(source) => {
                anyhow::anyhow!("bad URL {safe_url}: {source}")
            }
            OneShotHttpError::NoHost => anyhow::anyhow!("URL missing host: {safe_url}"),
            // MLflow always allows HTTPS; reported rather than assumed away.
            OneShotHttpError::HttpsNotAllowed => {
                anyhow::anyhow!("mlflow: HTTPS refused for {safe_url} (internal error)")
            }
            OneShotHttpError::TlsServerName { host, source } => {
                anyhow::anyhow!("invalid TLS server name {host}: {source}")
            }
            OneShotHttpError::Connect { authority, source } => {
                let (host, port) = authority
                    .rsplit_once(':')
                    .unwrap_or((authority.as_str(), ""));
                anyhow::anyhow!("connect to {host}:{port} failed: {source}")
            }
            OneShotHttpError::TlsHandshake(source) => {
                anyhow::anyhow!("TLS handshake failed: {source}")
            }
            OneShotHttpError::RequestBuild(source) => {
                anyhow::anyhow!("failed to build request: {source}")
            }
            OneShotHttpError::HttpHandshake(source) => {
                anyhow::anyhow!("HTTP handshake failed: {source}")
            }
            OneShotHttpError::Send(source) => anyhow::anyhow!("request failed: {source}"),
            OneShotHttpError::BodyRead(source) => {
                anyhow::anyhow!("reading response failed: {source}")
            }
            OneShotHttpError::RuntimeBuild(_)
            | OneShotHttpError::ThreadSpawn(_)
            | OneShotHttpError::TimedOut
            | OneShotHttpError::ThreadPanicked => {
                // send_http is layer 1 and does not produce layer-2 scaffolding
                // errors; reported rather than assumed away.
                anyhow::anyhow!("mlflow: unexpected transport scaffolding error for {safe_url}")
            }
        })?;

        Ok((response.status.as_u16(), response.body.to_vec()))
    }
}

mod file_store {
    use super::{
        MlflowExportConfig, MlflowMetric, MlflowRunIdentity, ResolvedArtifact, terminal_status,
        unix_millis,
    };
    use anyhow::Context as _;
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicU8, Ordering},
    };

    static TERMINAL_WRITE_LOCK: Mutex<()> = Mutex::new(());

    pub(super) fn create_run(
        root: &Path,
        cfg: &MlflowExportConfig,
        experiment: &str,
        run_name: &str,
    ) -> anyhow::Result<MlflowRunIdentity> {
        std::fs::create_dir_all(root)?;
        let experiment_id = resolve_experiment(root, experiment)?;
        let parent_run_id = match cfg.parent_run_id.as_deref() {
            Some(parent) if find_run_dir(root, parent)?.is_some() => Some(parent.to_string()),
            Some(parent) => {
                tracing::warn!(
                    parent_run_id = parent,
                    "MLflow parent run was not found; creating a root run instead"
                );
                None
            }
            None => None,
        };
        let (run_id, run_dir) = claim_run_dir(
            &root.join(&experiment_id),
            &experiment_id,
            cfg.benchmark_id.as_deref(),
            run_name,
            parent_run_id.as_deref(),
        )?;
        for sub in ["metrics", "params", "tags", "artifacts"] {
            std::fs::create_dir_all(run_dir.join(sub))?;
        }
        let start_time = unix_millis();
        let artifact_uri = run_dir.join("artifacts").display().to_string();
        let run = MlflowRunIdentity {
            experiment: experiment.to_string(),
            run_id,
            run_name: run_name.to_string(),
            parent_run_id,
            artifact_uri,
        };
        let mut tags = cfg.tags.clone();
        tags.insert("mlflow.runName".to_string(), run_name.to_string());
        if let Some(parent) = &run.parent_run_id {
            tags.insert("mlflow.parentRunId".to_string(), parent.clone());
        }
        if let Some(benchmark_id) = &cfg.benchmark_id {
            tags.insert("benchmark_id".to_string(), benchmark_id.clone());
        }
        write_values(&run_dir.join("tags"), "tag", &tags)?;
        write_run_meta(root, &run, start_time, None, "RUNNING")?;
        Ok(run)
    }

    pub(super) fn log_batch(
        root: &Path,
        run: &MlflowRunIdentity,
        metrics: &[MlflowMetric],
        params: &BTreeMap<String, String>,
        tags: &BTreeMap<String, String>,
    ) -> anyhow::Result<()> {
        use std::io::Write as _;

        let run_dir = run_dir(root, run)?;
        if !run_dir.is_dir() {
            anyhow::bail!("MLflow FileStore run {} does not exist", run.run_id);
        }
        for metric in metrics {
            // Metric keys may carry the `system/` namespace prefix, so a
            // metric file can live in a subdirectory of `metrics/`. Fail
            // closed on any key that is not a plain relative path of normal
            // components before creating those directories: a key must never
            // escape the run's metrics directory.
            if !is_safe_relative_key(&metric.key) {
                anyhow::bail!(
                    "MLflow FileStore metric key is not a safe relative path: {:?}",
                    metric.key
                );
            }
            let path = run_dir.join("metrics").join(&metric.key);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let mut file = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            writeln!(
                file,
                "{} {} {}",
                metric.timestamp_ms, metric.value, metric.step
            )?;
        }
        write_values(&run_dir.join("params"), "param", params)?;
        write_values(&run_dir.join("tags"), "tag", tags)?;
        Ok(())
    }

    /// A FileStore value key must be a nonempty relative path of normal
    /// components. Metric keys may carry the `system/` namespace prefix and
    /// tag keys come straight from `--mlflow-tag`, so one rule covers both: a
    /// key must never escape the directory that owns it. An absolute key
    /// would replace the joined root entirely, and a `..` component would
    /// climb out of the run's `tags`/`params` directory. A namespaced key such
    /// as `team.suite/name` is a plain relative path and stays valid.
    fn is_safe_relative_key(key: &str) -> bool {
        !key.is_empty()
            && Path::new(key)
                .components()
                .all(|component| matches!(component, std::path::Component::Normal(_)))
    }

    fn write_values(
        root: &Path,
        kind: &str,
        values: &BTreeMap<String, String>,
    ) -> anyhow::Result<()> {
        for (key, value) in values {
            if !is_safe_relative_key(key) {
                anyhow::bail!("MLflow FileStore {kind} key is not a safe relative path: {key:?}");
            }
            std::fs::write(root.join(key), value)?;
        }
        Ok(())
    }

    pub(super) fn run_dir(
        root: &Path,
        run: &MlflowRunIdentity,
    ) -> anyhow::Result<std::path::PathBuf> {
        Ok(experiment_id_by_name(root, &run.experiment)?
            .map(|experiment_id| root.join(experiment_id).join(&run.run_id))
            .unwrap_or_else(|| root.join("__missing__").join(&run.run_id)))
    }

    pub(super) fn validate_run(
        root: &Path,
        expected: &MlflowRunIdentity,
        expected_benchmark_id: Option<&str>,
    ) -> anyhow::Result<bool> {
        let Some(experiment_id) = experiment_id_by_name(root, &expected.experiment)? else {
            return Ok(false);
        };
        let run_dir = root.join(&experiment_id).join(&expected.run_id);
        let meta = match std::fs::read_to_string(run_dir.join("meta.yaml")) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let parent_run_id = match std::fs::read_to_string(run_dir.join("tags/mlflow.parentRunId")) {
            Ok(parent) => Some(parent),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        let benchmark_id = match std::fs::read_to_string(run_dir.join("tags/benchmark_id")) {
            Ok(benchmark_id) => Some(benchmark_id),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        Ok(
            yaml_field(&meta, "run_id").as_deref() == Some(expected.run_id.as_str())
                && yaml_field(&meta, "experiment_id").as_deref() == Some(experiment_id.as_str())
                && yaml_field(&meta, "run_name").as_deref() == Some(expected.run_name.as_str())
                && yaml_field(&meta, "artifact_uri").is_some_and(|artifact_uri| {
                    super::metadata::artifact_uri_matches(&artifact_uri, &expected.artifact_uri)
                })
                && parent_run_id.as_deref() == expected.parent_run_id.as_deref()
                && benchmark_id.as_deref() == expected_benchmark_id,
        )
    }

    fn find_run_dir(root: &Path, run_id: &str) -> anyhow::Result<Option<std::path::PathBuf>> {
        use anyhow::Context as _;

        let experiments = std::fs::read_dir(root).with_context(|| {
            format!(
                "failed to list the MLflow FileStore root {} while locating run {run_id}",
                root.display()
            )
        })?;
        for experiment in experiments {
            let experiment = experiment.with_context(|| {
                format!(
                    "failed to read an entry of the MLflow FileStore root {} while locating run {run_id}",
                    root.display()
                )
            })?;
            if !experiment.path().is_dir() {
                continue;
            }
            let candidate = experiment.path().join(run_id);
            if candidate.is_dir() {
                return Ok(Some(candidate));
            }
        }
        Ok(None)
    }

    /// Find an experiment by name or create it under the id derived from it.
    ///
    /// Experiments are unique by name, so concurrent creators of one name
    /// converge on one directory instead of minting two same-named
    /// experiments. A directory already at the derived id is adopted only as
    /// this experiment: one naming another experiment, or a deleted experiment
    /// kept under that id in `.trash`, fails closed rather than being
    /// rewritten or shadowed.
    fn resolve_experiment(root: &Path, name: &str) -> anyhow::Result<String> {
        if let Some(id) = experiment_id_by_name(root, name)? {
            return Ok(id);
        }
        let experiment_id = derive_experiment_id(name);
        if root.join(".trash").join(&experiment_id).exists() {
            anyhow::bail!(
                "MLflow FileStore experiment {name:?} exists in deleted state as .trash/{experiment_id}; \
                 restore it or permanently delete it from .trash to reuse the name"
            );
        }
        let exp_dir = root.join(&experiment_id);
        match std::fs::create_dir(&exp_dir) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error.into()),
        }
        let creation_time = unix_millis();
        let artifact_location = exp_dir.display().to_string();
        let meta = experiment_meta_yaml(&experiment_id, name, &artifact_location, creation_time);
        publish_experiment_meta(&exp_dir, meta.as_bytes())?;
        // A concurrent creator may have published first. Only its complete,
        // no-follow metadata can authorize adopting this experiment directory.
        let meta = read_experiment_meta(&exp_dir.join("meta.yaml"))?;
        if yaml_field(&meta, "name").as_deref() != Some(name) {
            anyhow::bail!(
                "MLflow FileStore experiment id {experiment_id} derived for {name:?} \
                 belongs to another experiment"
            );
        }
        Ok(experiment_id)
    }

    /// Publish complete metadata without replacing a concurrent or foreign winner.
    fn publish_experiment_meta(experiment_dir: &Path, bytes: &[u8]) -> anyhow::Result<()> {
        let (temporary_name, file) =
            aiperf_core::fsio::staging_name::create_staged("meta.yaml", |name| {
                // Exclusive creation rejects an occupied leaf, including a
                // symlink, while retaining FileStore's normal umask-based mode.
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(experiment_dir.join(name))
            })?;
        let temporary = experiment_dir.join(temporary_name);
        let result = (|| -> anyhow::Result<()> {
            use std::io::Write as _;

            let mut file = file;
            file.write_all(bytes)?;
            file.sync_all()?;
            drop(file);
            match std::fs::hard_link(&temporary, experiment_dir.join("meta.yaml")) {
                Ok(()) => Ok(()),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(error) => Err(error.into()),
            }
        })();
        // The writer is closed even on failure, allowing cleanup on Windows too.
        let cleanup = std::fs::remove_file(&temporary);
        result?;
        cleanup?;
        Ok(())
    }

    fn read_experiment_meta(path: &Path) -> std::io::Result<String> {
        use std::io::Read as _;

        let mut meta = String::new();
        aiperf_core::fsio::artifact_file::open_no_follow(path)?.read_to_string(&mut meta)?;
        Ok(meta)
    }

    fn experiment_id_by_name(root: &Path, name: &str) -> anyhow::Result<Option<String>> {
        use anyhow::Context as _;

        let entries = std::fs::read_dir(root).with_context(|| {
            format!(
                "failed to list the MLflow FileStore root {} while resolving experiment {name:?}",
                root.display()
            )
        })?;
        for entry in entries {
            let entry = entry.with_context(|| {
                format!(
                    "failed to read an entry of the MLflow FileStore root {} while resolving experiment {name:?}",
                    root.display()
                )
            })?;
            let path = entry.path();
            if !path.is_dir() || entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if let Ok(meta) = read_experiment_meta(&path.join("meta.yaml"))
                && yaml_field(&meta, "name").as_deref() == Some(name)
                && let Some(id) = yaml_field(&meta, "experiment_id")
            {
                return Ok(Some(id));
            }
        }
        Ok(None)
    }

    pub(super) fn copy_artifacts(
        root: &Path,
        run: &MlflowRunIdentity,
        artifacts: &[ResolvedArtifact],
    ) -> anyhow::Result<Vec<String>> {
        let dest_root = run_dir(root, run)?.join("artifacts");
        let mut uploaded = Vec::new();
        for artifact in artifacts {
            let dir = if artifact.artifact_path.is_empty() {
                dest_root.clone()
            } else {
                dest_root.join(&artifact.artifact_path)
            };
            std::fs::create_dir_all(&dir)?;
            let dest = dir.join(&artifact.file_name);
            std::fs::copy(&artifact.source, &dest).with_context(|| {
                format!(
                    "failed to copy artifact into MLflow FileStore: {}",
                    artifact.source.display()
                )
            })?;
            uploaded.push(artifact.destination());
        }
        Ok(uploaded)
    }

    pub(super) fn terminate_run(
        root: &Path,
        run: &MlflowRunIdentity,
        terminal_intent: &Arc<AtomicU8>,
    ) -> anyhow::Result<()> {
        let _guard = TERMINAL_WRITE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let status = terminal_status(terminal_intent.load(Ordering::Acquire));
        let run_dir = run_dir(root, run)?;
        let existing = std::fs::read_to_string(run_dir.join("meta.yaml"))?;
        if yaml_field(&existing, "status").as_deref() == Some("5") && status != "KILLED" {
            return Ok(());
        }
        let start_time = yaml_field(&existing, "start_time")
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or_else(unix_millis);
        write_run_meta(root, run, start_time, Some(unix_millis()), status)
    }

    fn write_run_meta(
        root: &Path,
        run: &MlflowRunIdentity,
        start_time: u64,
        end_time: Option<u64>,
        status: &str,
    ) -> anyhow::Result<()> {
        let run_dir = run_dir(root, run)?;
        let experiment_id = run_dir
            .parent()
            .and_then(Path::file_name)
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| anyhow::anyhow!("MLflow FileStore run has no experiment directory"))?;
        let status_code = status_code(status);
        let meta = run_meta_yaml(
            &run.run_id,
            &experiment_id,
            &run.run_name,
            &run.artifact_uri,
            start_time,
            end_time,
            status_code,
        );
        std::fs::write(run_dir.join("meta.yaml"), meta)?;
        Ok(())
    }

    fn status_code(status: &str) -> u8 {
        match status {
            "FINISHED" => 3,
            "FAILED" => 4,
            "KILLED" => 5,
            _ => 1,
        }
    }

    /// Domain of a derived FileStore experiment id.
    const EXPERIMENT_ID_DOMAIN: &[u8] = b"aiperf.mlflow.file-store.experiment-id.v1";

    /// Domain of a derived FileStore run id.
    const RUN_ID_DOMAIN: &[u8] = b"aiperf.mlflow.file-store.run-id.v1";

    /// The experiment id derived from `name`: at most 15 decimal digits, the
    /// integer shape of the ids MLflow's FileStore mints at random.
    pub(super) fn derive_experiment_id(name: &str) -> String {
        let digest = aiperf_core::digest::field_digest::domain_hash(
            EXPERIMENT_ID_DOMAIN,
            &[name.as_bytes()],
        );
        let mut value = [0_u8; 8];
        value.copy_from_slice(&digest[..8]);
        (u64::from_le_bytes(value) % 1_000_000_000_000_000).to_string()
    }

    /// The 32-lowercase-hexadecimal-digit run id derived from the run identity
    /// and its ordinal among that identity's runs in the experiment, in the
    /// shape of the `uuid4().hex` ids MLflow mints at random. An optional field
    /// carries a presence tag, so an absent value never equals an empty one.
    pub(super) fn derive_run_id(
        experiment_id: &str,
        benchmark_id: Option<&str>,
        run_name: &str,
        parent_run_id: Option<&str>,
        ordinal: u32,
    ) -> String {
        let presence = |value: Option<&str>| -> &'static [u8] {
            if value.is_some() { b"some" } else { b"none" }
        };
        let digest = aiperf_core::digest::field_digest::domain_hash(
            RUN_ID_DOMAIN,
            &[
                experiment_id.as_bytes(),
                presence(benchmark_id),
                benchmark_id.unwrap_or_default().as_bytes(),
                run_name.as_bytes(),
                presence(parent_run_id),
                parent_run_id.unwrap_or_default().as_bytes(),
                &ordinal.to_le_bytes(),
            ],
        );
        digest[..16]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    /// Claim the first free run directory derived for this run identity.
    ///
    /// The exclusive create never adopts or rewrites an existing run: an
    /// occupied candidate advances the ordinal without an artificial cap. Any
    /// other error fails closed.
    fn claim_run_dir(
        experiment_dir: &Path,
        experiment_id: &str,
        benchmark_id: Option<&str>,
        run_name: &str,
        parent_run_id: Option<&str>,
    ) -> anyhow::Result<(String, std::path::PathBuf)> {
        for ordinal in 0..=u32::MAX {
            let run_id = derive_run_id(
                experiment_id,
                benchmark_id,
                run_name,
                parent_run_id,
                ordinal,
            );
            let run_dir = experiment_dir.join(&run_id);
            match std::fs::create_dir(&run_dir) {
                Ok(()) => return Ok((run_id, run_dir)),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
        }
        anyhow::bail!(
            "MLflow FileStore experiment {experiment_id} exhausted the 32-bit run ordinal domain; \
             refusing to reuse an occupied run"
        )
    }

    fn run_meta_yaml(
        run_id: &str,
        experiment_id: &str,
        run_name: &str,
        artifact_uri: &str,
        start_time: u64,
        end_time: Option<u64>,
        status: u8,
    ) -> String {
        let end_time = end_time
            .map(|value| value.to_string())
            .unwrap_or_else(|| "null".to_string());
        format!(
            "artifact_uri: {artifact_uri}\n\
             end_time: {end_time}\n\
             entry_point_name: ''\n\
             experiment_id: '{experiment_id}'\n\
             lifecycle_stage: active\n\
             run_id: {run_id}\n\
             run_name: {run_name}\n\
             run_uuid: {run_id}\n\
             source_name: ''\n\
             source_type: 4\n\
             source_version: ''\n\
             start_time: {start_time}\n\
             status: {status}\n\
             user_id: aiperf\n"
        )
    }

    fn experiment_meta_yaml(
        experiment_id: &str,
        name: &str,
        artifact_location: &str,
        creation_time: u64,
    ) -> String {
        format!(
            "artifact_location: {artifact_location}\n\
             creation_time: {creation_time}\n\
             experiment_id: '{experiment_id}'\n\
             last_update_time: {creation_time}\n\
             lifecycle_stage: active\n\
             name: {name}\n"
        )
    }

    /// Extract a scalar `key: value` field from a minimal YAML document,
    /// stripping surrounding quotes. Sufficient for the flat meta files we read.
    fn yaml_field(yaml: &str, key: &str) -> Option<String> {
        for line in yaml.lines() {
            let line = line.trim_end();
            if let Some(rest) = line.strip_prefix(&format!("{key}:")) {
                let value = rest.trim().trim_matches('\'').trim_matches('"');
                return Some(value.to_string());
            }
        }
        None
    }
}

#[cfg(test)]
mod tests;
