// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Weights & Biases sink: offline `.wandb` datastore by default, or explicit
//! native online run and artifact upload.
//!
//! Offline mode writes `wandb/offline-run-<ts>-<id>/` with the W&B 0.28.0
//! length-prefixed protobuf datastore framing consumed by `wandb sync`.
//!
//! # Offline records (accepted by the wandb datastore decoder)
//! - `HeaderRecord` (datastore version stamps).
//! - `RunRecord` — run id, project, entity, display name, tags, start time, the
//!   full config delta (`ConfigRecord`), and the init telemetry snapshot.
//! - `FilesRecord` — `requirements.txt` (the native environment capture: the
//!   producing `aiperf==<version>` pin) and the content-addressed
//!   `wandb.Table`-format `media/table/summary_metrics_0_<sha256[..20]>.table.json`
//!   file, preserving table columns and rows.
//! - `TelemetryRecord` — the honest native telemetry surface (feature flags for
//!   what the run did plus the platform; no Python/SDK facts are fabricated).
//! - `ArtifactRecord` — the implicit `run_table` artifact (manifest entry
//!   referencing the staged `Table.to_json` payload copy) and, when eligible
//!   files exist, the versioned `aiperf-run` artifact (manifest entries
//!   referencing exporter-staged copies of the original benchmark files).
//! - `HistoryRecord` + `SummaryRecord` — the complete report's visible table
//!   cells as unrounded `metrics/<tag>/<stat>` scalar items (one per finite
//!   stat), plus `_step` / `_runtime`. Incomplete reports emit no metric scalars.
//! - `RunExitRecord`.
//!
//! # Artifact contract
//! - Tags: `aiperf-<version>` (from `NativeReport::aiperf_version`),
//!   `benchmark-<id8>` (from the benchmark id), then user tags.
//! - Table columns: `["Metric", *DEFAULT_STAT_KEYS]` where
//!   `DEFAULT_STAT_KEYS = ("avg","min","max","p99","p90","p50","std")`; one row
//!   per metric, each finite stat rounded to two decimals and non-finite stats null.
//! - Config: the full redacted config plus `aiperf.cli_command`, split into
//!   per-key `ConfigItem`s.
//! - The metric row **label** uses the catalog short header when available,
//!   otherwise the configured console header, then the raw key; short headers
//!   flagged to hide units omit the suffix. Row visibility and order mirror the console
//!   Real-Time Metrics table: only metrics registered in
//!   [`ConsoleTxtExportConfig::metrics`] with a group in
//!   `{effective, active, usage, cache, prediction, audio, reasoning, default}`
//!   (excluding `spec_decode` and unregistered metrics) and without the
//!   `internal`/`experimental`/`error_only` flags are included, sorted by
//!   `display_order`.
//!
//! # Offline artifact staging
//! The offline datastore stages the artifact surface so `wandb sync` can
//! recover the versioned bundles. Manifests reference exporter-staged copies
//! under `wandb/artifacts/staging/export-<run-id>/` (the SDK's mutable-policy
//! semantics): collected files are copied from a verified anchored re-open —
//! the digest pass's inode/length/mtime is re-verified at copy time — into
//! exclusively created leaves under no-follow directory components, so a
//! pre-sync symlink swap of a source file or a pre-planted staging symlink
//! cannot redirect or corrupt the later `wandb sync` upload. The anchored
//! writer is Unix-only; non-Unix offline exports skip both artifact records
//! rather than weakening path safety.
//!
//! # Configuration contract
//! Because `NativeReport` carries neither the full config blob, redacted CLI
//! command, nor benchmark id, callers supply:
//! `project`, `entity`, `run_name`, `tags` (user tags only), `benchmark_id`,
//! `config_json` (the serialized redacted config object), `cli_command`
//! (already redacted). See [`WandbExportConfig`].

/// Package handle applying every exporter declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct WandbExporters;

/// Private marker selecting this crate's exporter registrations.
struct WandbExportersMarker;

impl WandbExporters {
    /// Apply this crate's exporter registrations to `registry`.
    pub fn apply<R>(
        registry: &mut R,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError>
    where
        R: crate::report::model::exporter::ExporterRegistrySink + Clone,
    {
        crate::report::model::exporter::apply_exporter_bundle::<WandbExportersMarker, R>(registry)
    }
}

pub mod datastore;
// Online uploads need Unix no-follow file access; the whole module is
// Unix-only, so Windows keeps the offline datastore and fails closed here.
#[cfg(unix)]
mod online;
/// Actual online client and file-custody seams for native integration proofs.
#[cfg(all(unix, feature = "test-util"))]
#[doc(hidden)]
pub use online::integration_support as online_probe;
pub mod proto;

#[cfg(test)]
mod tests;

use std::fs;
use std::path::Path;
use std::time::Duration;

use anyhow::Context;
#[cfg(unix)]
use base64::Engine as _;
use chrono::{Datelike, Timelike, Utc};
use sha2::{Digest as _, Sha256};

use crate::report::model::exporter::Exporter;
use crate::report::model::exporter::ExporterFailurePolicy;
use crate::report::model::exporter::FileExport;
use crate::report::model::exporter::FileExportOrder;
use aiperf_core::cpython_compat::round::round_digits;
use aiperf_core::model::exchange::redact::redact_url;
use aiperf_core::model::metrics::catalog::CATALOG;
use aiperf_core::model::report::console_group::MetricConsoleGroup;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_sdk::{
    CanonicalReportStats, default_run_name, flatten_report_stats,
};
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_output::SummarySeries;
use aiperf_core::model::report::report_output::finite_guarded;
use aiperf_core::model::report::report_output::summary_series;
use aiperf_core::model::report::report_view::ReportView;

/// Summary table stat columns.
const STAT_COLUMN_KEYS: [&str; 7] = ["avg", "min", "max", "p99", "p90", "p50", "std"];

/// Producer version stamp written into the datastore header.
const HEADER_PRODUCER: &str = "aiperf-native-wandb";
/// Minimum consumer able to read the streams we emit.
const HEADER_MIN_CONSUMER: &str = "0.65.0";
const SYNC_TIMEOUT: Duration = Duration::from_secs(10);

pub(crate) use aiperf_core::model::report::export_config::WandbExportConfig;

/// The W&B [`Exporter`] (offline `.wandb` transaction log).
pub struct WandbExporter;

impl Exporter for WandbExporter {
    fn name(&self) -> &'static str {
        "wandb"
    }

    fn failure_policy(&self) -> ExporterFailurePolicy {
        ExporterFailurePolicy::Advisory
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.wandb.online || cfg.wandb.project.is_some()
    }

    /// Oracle `WandbDataExporter` runs when `wandb.enabled`, i.e. a project
    /// is set; its line names the artifact directory it
    /// uploads. Online mode alone uploads natively but is not announced.
    fn announced_files(&self, _report: &dyn ReportView, cfg: &ExportConfig) -> Vec<FileExport> {
        if cfg.wandb.project.is_none() {
            return Vec::new();
        }
        vec![FileExport::new(
            FileExportOrder::Wandb,
            FileExport::ARTIFACT_DIRECTORY,
        )]
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let wandb = &cfg.wandb;
        let project = wandb
            .project
            .as_deref()
            .context("W&B export enabled without a project")?;

        if wandb.online {
            if project.trim().is_empty() {
                anyhow::bail!("W&B online export requires a nonempty project");
            }
            if wandb.sync_url.is_some() {
                anyhow::bail!("W&B online export cannot use the offline sync receiver");
            }
            #[cfg(unix)]
            return online::export_online(report, artifact_dir, cfg, project);
            #[cfg(not(unix))]
            anyhow::bail!("W&B online artifact uploads require Unix no-follow file access");
        }

        let run_id = generate_run_id();
        let (dir_stamp, start_time) = utc_stamp();
        let run_name = wandb
            .run_name
            .clone()
            .unwrap_or_else(|| default_run_name_wandb(wandb.benchmark_id.as_deref()));
        let entity = wandb.entity.clone().unwrap_or_default();

        let run_dir = artifact_dir
            .join("wandb")
            .join(format!("offline-run-{dir_stamp}-{run_id}"));
        let files_dir = run_dir.join("files");
        fs::create_dir_all(files_dir.join("media").join("table"))
            .with_context(|| format!("creating W&B run dir {}", run_dir.display()))?;

        // Preserve the W&B table JSON shape on disk under the SDK's
        // content-addressed media name.
        let rows = build_metric_rows(report, &cfg.console_txt);
        let table_json = table_file_json(&rows)?;
        let (table_rel, _) = table_media_name(table_json.as_bytes());
        fs::write(files_dir.join(&table_rel), &table_json)
            .context("writing summary_metrics table file")?;

        // The native environment capture: the producing tool pin.
        fs::write(
            files_dir.join("requirements.txt"),
            requirements_txt(report, wandb),
        )
        .context("writing requirements.txt")?;

        // Artifact records stage copies under `wandb/artifacts/staging/` with
        // anchored no-follow creation (the SDK's mutable-policy semantics), so
        // a pre-sync symlink swap of a source file or the staging path cannot
        // redirect the later `wandb sync` upload. The anchored writer is
        // Unix-only, so non-Unix offline exports skip both artifact records
        // rather than weakening path safety.
        #[cfg(unix)]
        let (table_artifact, run_artifact) = {
            // The implicit run_table artifact's payload is the Table.to_json
            // form (not the run-media JSON).
            let table_artifact_bytes = online::artifact_table_json(&rows)?;
            let staged_table = online::stage_generated_payload(
                artifact_dir,
                &run_id,
                Path::new("run_table/summary_metrics.table.json"),
                &table_artifact_bytes,
            )?;
            let table_artifact = online::artifact_record(
                &run_id,
                project,
                &entity,
                "run_table",
                &format!("run-{run_id}-summary_metrics"),
                vec![proto::ArtifactManifestEntry {
                    path: "summary_metrics.table.json".to_string(),
                    digest: base64::engine::general_purpose::STANDARD
                        .encode(md5::Md5::digest(&table_artifact_bytes)),
                    size: table_artifact_bytes.len() as i64,
                    local_path: staged_table
                        .to_str()
                        .context("W&B staging path is not UTF-8")?
                        .to_string(),
                }],
            );
            let entries = online::stage_artifact_manifest_entries(artifact_dir, &run_id)?;
            let run_artifact = (!entries.is_empty()).then(|| {
                online::artifact_record(
                    &run_id,
                    project,
                    &entity,
                    "aiperf-run",
                    &format!("aiperf-{run_id}"),
                    entries,
                )
            });
            (Some(table_artifact), run_artifact)
        };
        #[cfg(not(unix))]
        let (table_artifact, run_artifact): (
            Option<proto::ArtifactRecord>,
            Option<proto::ArtifactRecord>,
        ) = (None, None);

        let tags = build_tags(report, wandb);
        let config_items = build_config_items(wandb)?;
        let init_telemetry = telemetry_record(false, false);

        let mut store = datastore::DataStore::new();
        let mut num: i64 = 0;

        // 1. header
        num += 1;
        store.write(
            &proto::Record {
                num,
                header: Some(proto::HeaderRecord {
                    version_info: Some(proto::VersionInfo {
                        producer: HEADER_PRODUCER.to_string(),
                        min_consumer: HEADER_MIN_CONSUMER.to_string(),
                    }),
                    info: Some(record_info(&run_id)),
                }),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 2. run (with the init telemetry snapshot)
        num += 1;
        store.write(
            &proto::Record {
                num,
                run: Some(proto::RunRecord {
                    run_id: run_id.clone(),
                    entity: entity.clone(),
                    project: project.to_string(),
                    config: Some(proto::ConfigRecord {
                        update: config_items,
                        info: None,
                    }),
                    display_name: run_name.clone(),
                    tags,
                    host: hostname(),
                    start_time: Some(start_time),
                    telemetry: Some(init_telemetry.clone()),
                    info: Some(record_info(&run_id)),
                }),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 3. files (requirements.txt)
        num += 1;
        store.write(
            &proto::Record {
                num,
                files: Some(proto::FilesRecord {
                    files: vec![proto::FilesItem {
                        path: "requirements.txt".to_string(),
                        policy: 0, // NOW
                        r#type: 1, // WANDB
                    }],
                    info: Some(record_info(&run_id)),
                }),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 4. telemetry (init)
        num += 1;
        store.write(
            &proto::Record {
                num,
                telemetry: Some(init_telemetry),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 5. artifact (the implicit run_table artifact, Unix staging only)
        if let Some(table_artifact) = table_artifact {
            num += 1;
            store.write(
                &proto::Record {
                    num,
                    artifact: Some(table_artifact),
                    ..Default::default()
                }
                .to_bytes(),
            );
        }

        // 6. files (the media table file)
        num += 1;
        store.write(
            &proto::Record {
                num,
                files: Some(proto::FilesRecord {
                    files: vec![proto::FilesItem {
                        path: table_rel.clone(),
                        policy: 1, // END
                        r#type: 2, // MEDIA
                    }],
                    info: Some(record_info(&run_id)),
                }),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 7. telemetry (table logged)
        num += 1;
        store.write(
            &proto::Record {
                num,
                telemetry: Some(telemetry_record(true, false)),
                ..Default::default()
            }
            .to_bytes(),
        );

        let history_items = build_history_items(
            &rows,
            report.run_summary().effective_incomplete_reason().is_none(),
        );
        // 8. history
        num += 1;
        store.write(
            &proto::Record {
                num,
                history: Some(proto::HistoryRecord {
                    item: history_items.clone(),
                    step: Some(proto::HistoryStep { num: 0 }),
                }),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 9. summary
        num += 1;
        store.write(
            &proto::Record {
                num,
                summary: Some(proto::SummaryRecord {
                    update: history_items
                        .into_iter()
                        .map(|item| proto::SummaryItem {
                            key: item.key,
                            nested_key: item.nested_key,
                            value_json: item.value_json,
                        })
                        .collect(),
                }),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 10. artifact (the versioned aiperf-run bundle), when eligible files exist
        if let Some(run_artifact) = run_artifact {
            num += 1;
            store.write(
                &proto::Record {
                    num,
                    artifact: Some(run_artifact),
                    ..Default::default()
                }
                .to_bytes(),
            );
        }

        // 11. telemetry (run finished)
        num += 1;
        store.write(
            &proto::Record {
                num,
                telemetry: Some(telemetry_record(true, true)),
                ..Default::default()
            }
            .to_bytes(),
        );

        // 12. exit
        num += 1;
        store.write(
            &proto::Record {
                num,
                exit: Some(proto::RunExitRecord {
                    exit_code: 0,
                    runtime: 0,
                    info: Some(record_info(&run_id)),
                }),
                control: Some(proto::Control { always_send: true }),
                ..Default::default()
            }
            .to_bytes(),
        );

        let wandb_path = run_dir.join(format!("run-{run_id}.wandb"));
        let datastore = store.into_bytes();
        fs::write(&wandb_path, &datastore)
            .with_context(|| format!("writing {}", wandb_path.display()))?;
        if let Some(sync_url) = wandb.sync_url.as_deref() {
            sync_datastore(
                sync_url,
                project,
                wandb.entity.as_deref(),
                &run_id,
                datastore,
            )?;
        }
        Ok(())
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::wandb::WandbExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "WandbExporter",
    },
    id: "wandb",
    emit_order: 1_001,
    register: |registry| {
        registry.register_declared_exporter("wandb", 1_001, std::sync::Arc::new(WandbExporter))
    },
});

/// POST an offline datastore to AIPerf's deliberately small W&B receiver seam.
///
/// This is not an implementation of W&B's private cloud API. It gives the native
/// exporter a deterministic server boundary for integration tests while keeping
/// the SDK-readable offline datastore as the production interoperability format.
///
/// A dedicated OS thread owns the throwaway `current_thread` runtime because the
/// call site runs inside an async context (`persist_prepared_report`); creating a
/// nested runtime from within an existing `block_on` panics.
fn sync_datastore(
    endpoint: &str,
    project: &str,
    entity: Option<&str>,
    run_id: &str,
    body: Vec<u8>,
) -> anyhow::Result<()> {
    use aiperf_core::transport_sdk::one_shot_http::{
        BodyReadPolicy, ConnectionDriverPolicy, OneShotHttpError, OneShotHttpRequest, send_one_shot,
    };

    // Redact at the emission site: this parse error is advisory (the run
    // continues) and is logged through the export dispatch's `tracing::warn!`
    // straight into the persisted run log, never through the CLI error
    // boundary. A malformed sync URL can carry a credential in its userinfo or
    // a `?token=`/`?sig=` query, so the raw endpoint must not reach the log.
    let shown_endpoint = redact_url(endpoint);
    let scheme = url::Url::parse(endpoint)
        .with_context(|| format!("wandb: invalid sync URL {shown_endpoint:?}"))?
        .scheme()
        .to_string();
    if scheme != "http" {
        anyhow::bail!("wandb: sync URL must use http (the receiver seam is test-only)");
    }

    let mut headers = vec![
        (
            hyper::header::CONTENT_TYPE.to_string(),
            "application/octet-stream".to_string(),
        ),
        ("x-wandb-project".to_string(), project.to_string()),
        ("x-wandb-run-id".to_string(), run_id.to_string()),
    ];
    if let Some(entity) = entity {
        headers.push(("x-wandb-entity".to_string(), entity.to_string()));
    }

    let request = OneShotHttpRequest {
        method: hyper::Method::POST,
        url: endpoint.to_string(),
        headers,
        body,
        timeout: SYNC_TIMEOUT,
        allow_https: false,
        connection_driver_policy: ConnectionDriverPolicy::DetachedWithDebugLog,
        on_body_read_error: BodyReadPolicy::Ignore,
    };

    let response = send_one_shot(request).map_err(|error| match error {
        OneShotHttpError::UrlParse(source) => {
            anyhow::anyhow!("wandb: invalid sync URL {shown_endpoint:?}: {source}")
        }
        OneShotHttpError::NoHost => anyhow::anyhow!("wandb: sync URL has no host"),
        // sync_datastore rejects a non-http scheme first and never allows TLS;
        // these are reported rather than assumed away.
        OneShotHttpError::HttpsNotAllowed => {
            anyhow::anyhow!("wandb: sync URL {shown_endpoint:?} requires HTTPS (internal error)")
        }
        OneShotHttpError::TlsServerName { .. } | OneShotHttpError::TlsHandshake(_) => {
            anyhow::anyhow!("wandb: unexpected TLS error for {shown_endpoint:?} (internal error)")
        }
        OneShotHttpError::Connect { authority, source } => {
            anyhow::anyhow!("wandb: connect {authority}: {source}")
        }
        OneShotHttpError::RequestBuild(source) => {
            anyhow::anyhow!("wandb: build sync request: {source}")
        }
        OneShotHttpError::HttpHandshake(source) => {
            anyhow::anyhow!("wandb: HTTP handshake: {source}")
        }
        OneShotHttpError::Send(source) => anyhow::anyhow!("wandb: send datastore: {source}"),
        // on_body_read_error is BodyReadPolicy::Ignore; reported if it occurs.
        OneShotHttpError::BodyRead(source) => {
            anyhow::anyhow!("wandb: datastore response body read failed: {source}")
        }
        OneShotHttpError::RuntimeBuild(source) => {
            anyhow::anyhow!("wandb: build sync runtime: {source}")
        }
        OneShotHttpError::ThreadSpawn(source) => {
            anyhow::anyhow!("wandb: start sync thread: {source}")
        }
        OneShotHttpError::TimedOut => {
            anyhow::anyhow!("wandb: sync timed out after {SYNC_TIMEOUT:?}")
        }
        OneShotHttpError::ThreadPanicked => anyhow::anyhow!("wandb: sync thread panicked"),
    })?;

    if !response.status.is_success() {
        anyhow::bail!("wandb: receiver returned HTTP {}", response.status);
    }
    Ok(())
}

/// One visible metric row: its stable tag, display label, and unrounded stat cells.
struct MetricRow {
    tag: String,
    label: String,
    cells: [Option<f64>; STAT_COLUMN_KEYS.len()],
}

/// Console-group allow-list for the summary table, mirroring the console
/// Real-Time Metrics table's `GROUP_ORDER` (`crate::export::console_txt`
/// module) but excluding `SpecDecode`, which the W&B summary table does not
/// render.
const ALLOWED_GROUPS: &[MetricConsoleGroup] = &[
    MetricConsoleGroup::Effective,
    MetricConsoleGroup::Active,
    MetricConsoleGroup::Usage,
    MetricConsoleGroup::Cache,
    MetricConsoleGroup::Prediction,
    MetricConsoleGroup::Audio,
    MetricConsoleGroup::Reasoning,
    MetricConsoleGroup::Default,
];

/// Build one row per profiling metric, filtered and ordered to match the
/// console Real-Time Metrics table: registered metrics only, excluding
/// internal/experimental/error-only flags and the `spec_decode` group, sorted
/// by `display_order`.
fn build_metric_rows(report: &dyn ReportView, cfg: &ConsoleTxtExportConfig) -> Vec<MetricRow> {
    let mut ordered: Vec<(u32, MetricRow)> = report
        .metrics()
        .iter()
        .filter_map(|(name, entry)| {
            let stats = match summary_series(&entry.series) {
                SummarySeries::Selected(series) => &series.stats,
                SummarySeries::Empty => return None,
                SummarySeries::NoAggregate => {
                    tracing::debug!(
                        metric = %name,
                        reason = "no_aggregate",
                        "skipping exporter metric without a unique summary series"
                    );
                    return None;
                }
                SummarySeries::Ambiguous => {
                    tracing::debug!(
                        metric = %name,
                        reason = "ambiguous",
                        "skipping exporter metric without a unique summary series"
                    );
                    return None;
                }
            };

            // Only metrics registered in the console metadata contribute a
            // row; an unrecognized tag is excluded entirely (unlike the
            // console table, which falls back to the default group).
            let meta = cfg.metrics.get(name)?;
            if meta.internal || meta.experimental || meta.error_only {
                return None;
            }
            let group = MetricConsoleGroup::from_config_str(&meta.group);
            if !ALLOWED_GROUPS.contains(&group) {
                return None;
            }
            let display_order = meta.display_order.unwrap_or(u32::MAX);

            let mut cells = [None; STAT_COLUMN_KEYS.len()];
            for (i, key) in STAT_COLUMN_KEYS.iter().enumerate() {
                cells[i] = stat_value(stats, key);
            }
            Some((
                display_order,
                MetricRow {
                    tag: name.clone(),
                    label: metric_label(name, entry, &meta.header),
                    cells,
                },
            ))
        })
        .collect();
    ordered.sort_by_key(|(display_order, _)| *display_order);
    ordered.into_iter().map(|(_, row)| row).collect()
}

/// Use the Python table's short-header precedence and optional unit suppression.
fn metric_label(name: &str, entry: &MetricEntry, header: &str) -> String {
    let spec = CATALOG.iter().find(|spec| spec.def.id == name);
    let short = spec.and_then(|spec| spec.short_header());
    let label = short
        .or_else(|| (!header.is_empty()).then_some(header))
        .unwrap_or(name);
    if short.is_some() && spec.is_some_and(|spec| spec.short_header_hide_unit()) {
        label.to_string()
    } else {
        format!("{label} ({})", entry.unit)
    }
}

/// Extract one stat key from the type-specific report statistics. The four
/// report-stat variants are matched once in the shared
/// [`flatten_report_stats`]; the single-valued scalar/counter variants fill
/// only the avg column, matching the oracle's avg-only `MetricResult` (its
/// table builder's `getattr(record, stat)` yields None for the unset stats).
fn stat_value(stats: &ReportStats, key: &str) -> Option<f64> {
    let canonical: CanonicalReportStats<'_> = flatten_report_stats(stats);
    let get = |value: Option<ReportValue>| value.and_then(finite_guarded);
    if canonical.single_value {
        match key {
            "avg" => get(canonical.avg),
            _ => None,
        }
    } else {
        match key {
            "avg" => get(canonical.avg),
            "min" => get(canonical.min),
            "max" => get(canonical.max),
            "std" => get(canonical.std),
            "p50" | "p90" | "p99" => get(canonical.percentiles.get(key).copied()),
            _ => None,
        }
    }
}

/// The `wandb.Table` on-disk JSON: `{"columns":[...],"data":[[...],...]}`.
fn table_file_json(rows: &[MetricRow]) -> anyhow::Result<String> {
    serde_json::to_string(&table_file_value(rows)).context("serializing summary_metrics table")
}

fn table_file_value(rows: &[MetricRow]) -> serde_json::Value {
    let mut columns: Vec<serde_json::Value> = vec![serde_json::json!("Metric")];
    columns.extend(STAT_COLUMN_KEYS.iter().map(|k| serde_json::json!(k)));

    let data: Vec<serde_json::Value> = rows
        .iter()
        .map(|row| {
            let mut cells = vec![serde_json::json!(row.label)];
            for cell in row.cells {
                cells.push(cell_json(cell.map(round2)));
            }
            serde_json::Value::Array(cells)
        })
        .collect();

    serde_json::json!({ "columns": columns, "data": data })
}

/// The SDK's content-addressed media name plus the full sha256 hex of the
/// table bytes: `media/table/summary_metrics_0_<sha256[..20]>.table.json`.
pub(crate) fn table_media_name(table: &[u8]) -> (String, String) {
    let sha = format!("{:x}", Sha256::digest(table));
    (
        format!("media/table/summary_metrics_0_{}.table.json", &sha[..20]),
        sha,
    )
}

/// The SDK's telemetry platform vocabulary: `sys.platform` plus machine arch.
fn telemetry_platform() -> String {
    let os = match std::env::consts::OS {
        "macos" => "darwin",
        "windows" => "win32",
        other => other,
    };
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    };
    format!("{os}-{arch}")
}

/// Telemetry record with the honest native field set: the feature flags for
/// what this run actually did and the platform. SDK-only facts (Python
/// version, CLI version, imported modules) are never fabricated.
fn telemetry_record(table: bool, finish: bool) -> proto::TelemetryRecord {
    proto::TelemetryRecord {
        feature: Some(proto::Feature {
            finish,
            offline: true,
            set_init_name: true,
            set_init_tags: true,
            set_init_config: true,
            table,
        }),
        platform: telemetry_platform(),
    }
}

/// The native `requirements.txt` capture: the producing tool pin. The SDK
/// freezes the Python environment; the native binary has none, so the run's
/// environment record is the `aiperf==<version>` line itself.
fn requirements_txt(report: &dyn ReportView, cfg: &WandbExportConfig) -> String {
    let version = cfg
        .aiperf_version
        .clone()
        .unwrap_or_else(|| report.aiperf_version().to_owned());
    format!("aiperf=={version}\n")
}

/// Build the oracle's ordered `metrics/<tag>/<stat>` scalars from the same
/// visible rows and unrounded finite cells as the table. Incomplete reports
/// must not publish comparable metric scalars.
fn build_metric_scalars(rows: &[MetricRow], is_complete: bool) -> Vec<(String, f64)> {
    if !is_complete {
        return Vec::new();
    }
    rows.iter()
        .flat_map(|row| {
            STAT_COLUMN_KEYS
                .iter()
                .enumerate()
                .filter_map(move |(i, key)| {
                    row.cells[i]
                        .filter(|value| value.is_finite())
                        .map(|value| (format!("metrics/{}/{key}", row.tag), value))
                })
        })
        .collect()
}

/// Build finite metric-scalar history items followed by step/runtime bookkeeping.
fn build_history_items(rows: &[MetricRow], is_complete: bool) -> Vec<proto::HistoryItem> {
    let mut items: Vec<_> = build_metric_scalars(rows, is_complete)
        .into_iter()
        .map(|(key, value)| proto::HistoryItem {
            key,
            nested_key: Vec::new(),
            value_json: json_number(value),
        })
        .collect();
    items.push(proto::HistoryItem {
        key: "_step".to_string(),
        nested_key: Vec::new(),
        value_json: "0".to_string(),
    });
    items.push(proto::HistoryItem {
        key: "_runtime".to_string(),
        nested_key: Vec::new(),
        value_json: "0".to_string(),
    });
    items
}

/// Tags: `aiperf-<version>`, `benchmark-<id8>`, then user tags (`_build_tags`).
fn build_tags(report: &dyn ReportView, cfg: &WandbExportConfig) -> Vec<String> {
    let aiperf_version = cfg
        .aiperf_version
        .clone()
        .unwrap_or_else(|| report.aiperf_version().to_owned());
    let mut tags = vec![format!("aiperf-{aiperf_version}")];
    if let Some(id) = &cfg.benchmark_id {
        let id8: String = id.chars().take(8).collect();
        if !id8.is_empty() {
            tags.push(format!("benchmark-{id8}"));
        }
    }
    tags.extend(cfg.tags.iter().cloned());
    tags
}

/// Serialize an already admitted config value, restoring only integer lexemes
/// outside the signed/unsigned 64-bit domain. The ordinary `Value` tree still
/// owns duplicate-key resolution, key order, scalar normalization and admission.
fn exact_config_value(
    raw: &serde_json::value::RawValue,
    admitted: &serde_json::Value,
) -> anyhow::Result<String> {
    match admitted {
        serde_json::Value::Object(map) => {
            // This lookup map also keeps the last raw occurrence. Its sorted
            // iteration is never used: the admitted map owns output ordering.
            let mut fields: std::collections::BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(raw.get()).context("decoding admitted config object")?;
            let mut entries = Vec::with_capacity(map.len());
            for (key, value) in map {
                let raw = fields
                    .remove(key)
                    .context("admitted config member missing")?;
                entries.push(format!(
                    "{}:{}",
                    serde_json::to_string(key)?,
                    exact_config_value(&raw, value)?
                ));
            }
            Ok(format!("{{{}}}", entries.join(",")))
        }
        serde_json::Value::Array(array) => {
            let elements: Vec<Box<serde_json::value::RawValue>> =
                serde_json::from_str(raw.get()).context("decoding admitted config array")?;
            anyhow::ensure!(
                elements.len() == array.len(),
                "admitted config array changed"
            );
            let entries = elements
                .iter()
                .zip(array)
                .map(|(raw, value)| exact_config_value(raw, value))
                .collect::<anyhow::Result<Vec<_>>>()?;
            Ok(format!("[{}]", entries.join(",")))
        }
        serde_json::Value::Number(_) => {
            let text = raw.get().trim();
            if text
                .bytes()
                .all(|byte| byte == b'-' || byte.is_ascii_digit())
                && text.parse::<i64>().is_err()
                && text.parse::<u64>().is_err()
            {
                Ok(text.to_owned())
            } else {
                serde_json::to_string(admitted).context("re-serializing config number")
            }
        }
        _ => serde_json::to_string(admitted).context("re-serializing config scalar"),
    }
}

/// Split the projected config JSON object into `ConfigItem`s, prepending the
/// `_wandb` bookkeeping key and appending `aiperf.cli_command`.
fn build_config_items(cfg: &WandbExportConfig) -> anyhow::Result<Vec<proto::ConfigItem>> {
    let mut items = vec![proto::ConfigItem {
        key: "_wandb".to_string(),
        nested_key: Vec::new(),
        value_json: "{}".to_string(),
    }];

    if let Some(raw) = &cfg.config_json {
        // Keep the full ordinary decoder as the admission oracle: raw capture
        // must not admit non-finite numbers, deeper trees or invalid JSON.
        let value: serde_json::Value =
            serde_json::from_str(raw).context("parsing projected wandb config_json")?;
        if let serde_json::Value::Object(map) = value {
            let mut fields: std::collections::BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(raw).context("decoding admitted wandb config_json")?;
            for (key, val) in map {
                let raw = fields
                    .remove(&key)
                    .context("admitted config member missing")?;
                items.push(proto::ConfigItem {
                    key,
                    nested_key: Vec::new(),
                    value_json: exact_config_value(&raw, &val)?,
                });
            }
        } else {
            anyhow::bail!("wandb config_json must be a JSON object");
        }
    }

    if let Some(cli) = &cfg.cli_command {
        items.push(proto::ConfigItem {
            key: "aiperf.cli_command".to_string(),
            nested_key: Vec::new(),
            value_json: serde_json::to_string(cli).context("serializing cli_command")?,
        });
    }
    Ok(items)
}

/// JSON for a table cell or scalar: a finite number, or `null` when absent/non-finite.
fn cell_json(value: Option<f64>) -> serde_json::Value {
    match value {
        Some(v) => serde_json::Number::from_f64(v)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        None => serde_json::Value::Null,
    }
}

/// JSON encoding of a finite number for a `value_json` field.
fn json_number(value: f64) -> String {
    serde_json::Number::from_f64(value)
        .map(|n| n.to_string())
        .unwrap_or_else(|| "null".to_string())
}

/// Python `round(x, 2)`; see [`round_digits`] for the mechanism. The
/// scale-then-round shortcut diverges on exact binary half cases — 0.125 must
/// render 0.12, not 0.13.
fn round2(value: f64) -> f64 {
    round_digits(value, 2)
}

/// Default run name `aiperf-<benchmark_id[:8]>`, or `aiperf-<epoch seconds>`
/// with no id — the oracle's `_derive_default_run_name` fallback
/// (`aiperf-{int(time.time())}`).
fn default_run_name_wandb(benchmark_id: Option<&str>) -> String {
    default_run_name(benchmark_id, || format!("aiperf-{}", unix_seconds()))
}

/// Seconds since the Unix epoch (the oracle's `int(time.time())`).
fn unix_seconds() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Per-record routing info stamped with the run/stream id.
fn record_info(run_id: &str) -> proto::RecordInfo {
    proto::RecordInfo {
        stream_id: run_id.to_string(),
    }
}

/// Name of the environment variable carrying the run record's host name.
///
/// @env type: string
/// @env default: const
/// @env description: Best-effort host name stamped into the run record's `host` field. Unset, empty, or non-Unicode values use the default host name.
pub(crate) const HOSTNAME_ENV: &str = "HOSTNAME";
const DEFAULT_HOSTNAME: &str = "localhost";

/// Best-effort host name for the run record.
///
/// The read goes through the environment owner; a non-Unicode value is treated
/// as absent (`read_raw` reports it as an error, which this best-effort field
/// discards) so the record falls back to the default host name.
fn hostname() -> String {
    aiperf_core::env::read_raw(HOSTNAME_ENV)
        .ok()
        .flatten()
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| DEFAULT_HOSTNAME.to_string())
}

/// An 8-character lowercase alphanumeric run id, matching the wandb id shape.
fn generate_run_id() -> String {
    use rand::Rng;
    const ALPHABET: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = rand::rng();
    (0..8)
        .map(|_| ALPHABET[rng.random_range(0..ALPHABET.len())] as char)
        .collect()
}

/// The `YYYYMMDD_HHMMSS` directory stamp and the matching start-time proto.
fn utc_stamp() -> (String, proto::Timestamp) {
    let now = Utc::now();
    let stamp = format!(
        "{:04}{:02}{:02}_{:02}{:02}{:02}",
        now.year(),
        now.month(),
        now.day(),
        now.hour(),
        now.minute(),
        now.second(),
    );
    let ts = proto::Timestamp {
        seconds: now.timestamp(),
        nanos: now.timestamp_subsec_nanos() as i32,
    };
    (stamp, ts)
}
