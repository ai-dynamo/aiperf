// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared per-phase artifact bundle contract (schema1): per-phase
//! `phases/<name>/` metrics JSON/CSV exports, optional GPU/server telemetry
//! JSON, and the post-run `phase_manifest.json` runtime entries.
//!
//! One renderer serves every caller: the local executor adapts its canonical
//! plan and telemetry runs to these plain values, and a distributed
//! controller supplies the accepted members' merged identities, windows,
//! metrics, and error groups. Both get identical gating (a bundle exists only
//! for more than one concrete phase), identical per-phase/per-artifact
//! failure isolation (siblings and the manifest are always attempted), and
//! one fail-closed aggregate error at the end.

use std::collections::BTreeMap;
use std::path::Path;

use crate::report::model::exporter::Exporter;
use aiperf_core::model::metrics::accumulator::AccumulatorSummary;
use aiperf_core::model::metrics::report::{NativeReport, RunOutcome};
use aiperf_core::model::metrics::sidecar::SidecarMetric;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::export_config::GenaiPerfExportConfig;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::report_output::BranchStats;
use aiperf_core::model::report::report_output::ReportError;
use aiperf_core::model::report::report_output::ReportGpuTelemetryFailure;
use aiperf_core::model::report::report_output::ReportGpuTelemetryStatus;
use aiperf_core::model::report::report_output::ReportServerMetricsMetadata;
use aiperf_core::model::report::report_output::ReportSummary;
use anyhow::{Context, Result, ensure};

use crate::export::server_metrics::PhaseExportHeader;

/// One phase's post-run facts for `phase_manifest.json`, in the oracle's
/// manifest-entry shape (`_phase_manifest_entry`).
struct PhaseManifestRuntimeEntry {
    /// Absolute phase position.
    phase_index: usize,
    /// Position among concrete profiling phases; `None` for a warmup phase.
    profiling_index: Option<usize>,
    /// Authored phase name.
    phase_name: String,
    /// `warmup` or `profiling`.
    phase_kind: &'static str,
    /// Wall-clock epoch ns.
    start_ns: Option<i64>,
    /// Wall-clock epoch ns of the last request end.
    end_ns: Option<i64>,
    /// Whether the phase was cancelled.
    was_cancelled: bool,
    /// Successful request count.
    successful_request_count: u64,
    /// Errored request count.
    error_request_count: u64,
    /// The phase's grouped terminal errors, first-seen representatives
    /// included.
    error_summary: Vec<ReportError>,
    /// Artifact paths relative to the artifact directory, by manifest key
    /// (`metrics_json`, `metrics_csv`, `server_metrics_json`, ...).
    artifacts: Vec<(&'static str, String)>,
}

impl PhaseManifestRuntimeEntry {
    fn json(&self) -> serde_json::Value {
        let mut entry = serde_json::Map::new();
        entry.insert("phase_index".into(), self.phase_index.into());
        entry.insert(
            "profiling_index".into(),
            self.profiling_index
                .map_or(serde_json::Value::Null, Into::into),
        );
        entry.insert("phase_name".into(), self.phase_name.clone().into());
        entry.insert("phase_kind".into(), self.phase_kind.into());
        entry.insert(
            "start_ns".into(),
            self.start_ns.map_or(serde_json::Value::Null, Into::into),
        );
        entry.insert(
            "end_ns".into(),
            self.end_ns.map_or(serde_json::Value::Null, Into::into),
        );
        entry.insert("was_cancelled".into(), self.was_cancelled.into());
        entry.insert(
            "successful_request_count".into(),
            self.successful_request_count.into(),
        );
        entry.insert(
            "error_request_count".into(),
            self.error_request_count.into(),
        );
        entry.insert(
            "total_request_count".into(),
            (self.successful_request_count + self.error_request_count).into(),
        );
        entry.insert(
            "error_summary".into(),
            serde_json::Value::Array(self.error_summary.iter().map(manifest_error).collect()),
        );
        for (key, path) in &self.artifacts {
            entry.insert((*key).into(), path.clone().into());
        }
        sorted_object(entry)
    }
}

/// One manifest `error_summary` item: the oracle's plain
/// `ErrorDetailsCount.model_dump(mode="json")` (`_phase_manifest_entry`) —
/// explicit nulls for absent optional fields,
/// unlike the summary export's `exclude_none` projection. Native carries no
/// free-form `details` payload (deliberately absent), so that key
/// is always an explicit null here, exactly as the oracle dumps an unset
/// `details`.
fn manifest_error(error: &ReportError) -> serde_json::Value {
    use serde_json::Value;
    let mut details = serde_json::Map::new();
    details.insert(
        "code".to_owned(),
        error.code.map_or(Value::Null, Value::from),
    );
    details.insert("type".to_owned(), Value::String(error.error_type.clone()));
    details.insert("message".to_owned(), Value::String(error.message.clone()));
    details.insert(
        "cause".to_owned(),
        error.cause.clone().map_or(Value::Null, Value::String),
    );
    details.insert(
        "cause_chain".to_owned(),
        error.cause_chain.clone().map_or(Value::Null, |chain| {
            Value::Array(chain.into_iter().map(Value::String).collect())
        }),
    );
    details.insert("details".to_owned(), Value::Null);
    let mut item = serde_json::Map::new();
    item.insert("count".to_owned(), Value::from(error.count as u64));
    item.insert("error_details".to_owned(), Value::Object(details));
    Value::Object(item)
}

/// Order an object's keys, as `orjson.OPT_SORT_KEYS` writes them.
fn sorted_object(map: serde_json::Map<String, serde_json::Value>) -> serde_json::Value {
    fn sort_value(value: serde_json::Value) -> serde_json::Value {
        match value {
            serde_json::Value::Object(map) => sorted_object(map),
            serde_json::Value::Array(values) => {
                serde_json::Value::Array(values.into_iter().map(sort_value).collect())
            }
            scalar => scalar,
        }
    }
    let sorted: BTreeMap<_, _> = map
        .into_iter()
        .map(|(key, value)| (key, sort_value(value)))
        .collect();
    serde_json::Value::Object(sorted.into_iter().collect())
}

/// Write the post-run `phase_manifest.json` for a run of more than one
/// phase, as the oracle does once its per-phase artifacts exist
/// (`_write_phase_manifest`): entries in phase order,
/// every key sorted, two-space indented, trailing newline.
fn write_phase_manifest_with_runtime(
    artifact_dir: &Path,
    entries: &[PhaseManifestRuntimeEntry],
) -> Result<()> {
    // The oracle builds no phase results for a lone concrete phase, so it
    // writes no manifest at all (`_build_phase_profile_results`).
    if entries.len() <= 1 {
        return Ok(());
    }
    let mut payload = serde_json::Map::new();
    payload.insert("schema_version".into(), 1.into());
    payload.insert(
        "phases".into(),
        serde_json::Value::Array(
            entries
                .iter()
                .map(PhaseManifestRuntimeEntry::json)
                .collect(),
        ),
    );
    let mut bytes =
        serde_json::to_vec_pretty(&sorted_object(payload)).context("serializing phase manifest")?;
    bytes.push(b'\n');
    let path = artifact_dir.join("phase_manifest.json");
    std::fs::write(&path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// Per-run bundle emission configuration shared by every caller.
pub struct PhaseBundleConfig {
    /// Run export visibility.
    pub visibility: MetricVisibility,
    /// Effective summary JSON policy from the typed run (enabled && json).
    /// The selected contract honors it; Native retains its existing phase JSON.
    pub metrics_json_enabled: bool,
    /// Per-phase summaries carry the run's stem: the oracle exports them under
    /// the same prefixed `profile_export_{json,csv}_file` names as the
    /// top-level summary.
    pub stem: Option<String>,
    /// Per-phase summaries preserve the run's envelope.
    pub envelope: aiperf_core::model::report::export_config::GenaiPerfEnvelope,
    /// The run origin's UTC instant; per-phase headers carry wall-clock epoch
    /// ns while the metrics windows stay on the run timeline.
    pub run_origin_utc_ns: Option<i64>,
    /// The run's benchmark id, carried into the per-phase server-metrics
    /// document.
    pub benchmark_id: String,
    /// The run's incomplete reason when the report covers a partial topology:
    /// every phase's report inherits it (each phase summary labels
    /// `is_complete: false` exactly like the root), separate from per-phase
    /// cancellation.
    pub incomplete_reason: Option<String>,
}

/// One concrete phase's bundle values: identity and lifecycle header, the
/// phase-scoped metrics export (any GPU phase summary already attached by the
/// caller), the phase's grouped terminal errors, and the optional per-phase
/// server-metrics projection.
pub struct PhaseBundleInput {
    /// Identity and lifecycle header, wall-clock dated.
    pub header: PhaseExportHeader,
    /// The phase's metrics export over its lifecycle window.
    pub metrics: AccumulatorSummary,
    /// The phase's grouped terminal errors in first-seen order.
    pub errors: Vec<ReportError>,
    /// The phase's server-metrics projection (rows plus report metadata), when
    /// the run's server-metrics wiring has one for this phase.
    pub server_metrics: Option<(BTreeMap<String, SidecarMetric>, ReportServerMetricsMetadata)>,
    /// The run's recorded GPU failure groups, inherited by phases that actually
    /// collected GPU series rather than synthesizing a lifecycle for empty phases.
    pub telemetry_failures: Vec<ReportGpuTelemetryFailure>,
    /// Execution incompleteness scoped to this phase, not earlier completed phases.
    pub incomplete_reason: Option<String>,
    /// This phase's own branch orchestration counters, when its workload
    /// publishes them.
    pub branch_stats: Option<BranchStats>,
}

impl PhaseBundleInput {
    /// Apply the exact secret inventory to every endpoint URL this phase's
    /// records and artifacts are rendered from: inference and sidecar series,
    /// the server-metrics projection and its metadata, and GPU failure
    /// endpoints. Redacting the inputs once keeps the phase records and the
    /// `phases/` bundle consistent with the redacted root report. An empty
    /// inventory is a no-op.
    pub fn redact_secret_values(
        &mut self,
        secrets: &aiperf_core::model::exchange::redact::SecretValues,
    ) {
        if secrets.is_empty() {
            return;
        }
        let redact = |url: &mut Option<String>| {
            if let Some(url) = url.as_mut() {
                *url = secrets.redact_url(url);
            }
        };
        for series in &mut self.metrics.inference_series {
            redact(&mut series.dimensions.endpoint_url);
        }
        let sidecars = self.metrics.sidecar_metrics.values_mut().chain(
            self.server_metrics
                .iter_mut()
                .flat_map(|(metrics, _)| metrics.values_mut()),
        );
        for series in sidecars.flat_map(|metric| metric.series.iter_mut()) {
            redact(&mut series.endpoint_url);
        }
        if let Some((_, metadata)) = self.server_metrics.as_mut() {
            metadata.redact_secret_values(secrets);
        }
        aiperf_core::model::report::report_output::redact_gpu_telemetry_failures(
            &mut self.telemetry_failures,
            secrets,
        );
    }
}

/// Whether this phase collected an identifiable GPU series. A failure group
/// alone never synthesizes a phase lifecycle or artifact.
fn phase_has_gpu_series(input: &PhaseBundleInput) -> bool {
    input.metrics.sidecar_metrics.values().any(|metric| {
        metric.series.iter().any(|series| {
            series.endpoint_url.is_some()
                && series.labels.as_ref().is_some_and(|labels| {
                    labels.contains_key("gpu")
                        && labels.contains_key("gpu_uuid")
                        && labels.contains_key("model_name")
                })
        })
    })
}

/// Build the native report for one phase from the same immutable inputs used by
/// the artifact renderer.
fn phase_native_report(input: &PhaseBundleInput, config: &PhaseBundleConfig) -> NativeReport {
    let header = &input.header;
    NativeReport::from_outcome(
        &input.metrics,
        &RunOutcome {
            summary: ReportSummary {
                was_cancelled: header.was_cancelled,
                run_origin_utc_ns: config.run_origin_utc_ns,
                incomplete_reason: config
                    .incomplete_reason
                    .clone()
                    .or_else(|| input.incomplete_reason.clone()),
                gpu_telemetry: phase_has_gpu_series(input).then(|| ReportGpuTelemetryStatus {
                    enabled: true,
                    failures: input.telemetry_failures.clone(),
                    ..Default::default()
                }),
                ..ReportSummary::default()
            },
            errors: input.errors.clone(),
            branch_stats: input.branch_stats,
            ..RunOutcome::default()
        },
    )
}

/// Lower the shared phase inputs to the native report's typed phase records.
/// No artifact is read: optional observability blocks are parsed from the same
/// canonical in-memory documents the renderer writes.
pub fn phase_profile_records(
    inputs: &[PhaseBundleInput],
    config: &PhaseBundleConfig,
) -> Result<Option<Vec<aiperf_core::model::metrics::PhaseProfileResults>>> {
    if inputs.len() <= 1 {
        return Ok(None);
    }
    let nested = |content: String, field: &str| -> Result<serde_json::Value> {
        let document: serde_json::Value = serde_json::from_str(&content)
            .context("decoding canonical in-memory phase observability JSON")?;
        Ok(document
            .get(field)
            .cloned()
            .unwrap_or(serde_json::Value::Null))
    };
    let mut records = Vec::with_capacity(inputs.len());
    for input in inputs {
        let header = &input.header;
        let report = phase_native_report(input, config);
        let telemetry_results =
            crate::export::genai_perf::phase_gpu_telemetry_json(header, &report)
                .map(|content| nested(content, "data"))
                .transpose()?;
        let server_metrics_results = input
            .server_metrics
            .as_ref()
            .map(|(metrics, metadata)| {
                let phase_report = NativeReport::from_outcome(
                    &input.metrics,
                    &RunOutcome {
                        server_metrics: metrics.clone(),
                        ..RunOutcome::default()
                    },
                );
                nested(
                    crate::export::server_metrics::phase_server_metrics_json(
                        header,
                        &phase_report.server_metrics,
                        metadata,
                        Some(config.benchmark_id.as_str()),
                    ),
                    "data",
                )
            })
            .transpose()?;
        let count = |tag| {
            input
                .metrics
                .finite_value(tag)
                .map_or(0, |value| value as u64)
        };
        records.push(aiperf_core::model::metrics::PhaseProfileResults {
            phase_index: Some(header.phase_index),
            profiling_index: header.profiling_index,
            phase_name: header.phase_name.clone(),
            phase_kind: header.phase_kind.clone(),
            records: report.metrics.clone(),
            start_ns: header.start_ns,
            end_ns: header.end_ns,
            baseline_start_ns: None,
            baseline_end_ns: None,
            was_cancelled: header.was_cancelled,
            successful_request_count: count(MetricTagId::RequestCount),
            error_request_count: count(MetricTagId::ErrorRequestCount),
            error_summary: input.errors.clone(),
            telemetry_results,
            server_metrics_results,
            telemetry_warnings: Vec::new(),
            server_metrics_warnings: Vec::new(),
            branch_stats: input.branch_stats,
        });
    }
    Ok(Some(records))
}

/// Write the per-phase artifact bundle: `phases/<name>/` metrics JSON/CSV for
/// every concrete phase, the optional GPU and server-metrics JSON documents,
/// and the post-run `phase_manifest.json`, as the oracle's
/// `_export_phase_metric_artifacts` writes them.
///
/// `phases` holds only CONCRETE phases (an actual measured start) in
/// configured order. Oracle parity:
/// a lone concrete phase writes neither
/// `phases/<name>/` exports nor `phase_manifest.json`, and the setup-time
/// identity manifest must not survive such a run. Writes are isolated per
/// phase and per artifact: a failed directory or file does not suppress its
/// siblings, only successful writes become manifest paths, and every failure
/// aggregates into one fail-closed error at the end.
pub fn write_phase_bundle(
    artifact_dir: &Path,
    phases: &[PhaseBundleInput],
    config: &PhaseBundleConfig,
) -> Result<()> {
    if phases.len() <= 1 {
        // The setup-time identity manifest (`create_run_artifacts`) must not
        // survive a run whose concrete phase set is a singleton.
        match std::fs::remove_file(artifact_dir.join("phase_manifest.json")) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("removing the setup-time phase manifest"),
        }
        return Ok(());
    }
    let per_phase_cfg = ExportConfig {
        visibility: config.visibility,
        genai_perf: GenaiPerfExportConfig {
            enabled: true,
            json: true,
            csv: true,
            stem: config.stem.clone(),
            // Per-phase summaries preserve the run's envelope and developer
            // visibility, but otherwise use empty export-policy defaults.
            // GenaiPerfExportConfig has exactly these 5 fields, so this literal
            // is complete on its own — no `..Default::default()` spread needed.
            envelope: config.envelope.clone(),
        },
        ..ExportConfig::default()
    };
    let exporter = crate::export::genai_perf::GenaiPerfV1Exporter;
    let mut manifest = Vec::with_capacity(phases.len());
    let mut failures = Vec::new();
    for input in phases {
        let header = &input.header;
        let phase_id = header.phase_name.as_str();
        let report = phase_native_report(input, config);
        let mut artifacts = Vec::new();
        // Isolate setup failures by phase and write failures by artifact. Counts
        // remain authoritative even when no files land; only successful writes
        // become paths in the manifest.
        let phase_result = (|| -> Result<()> {
            let export_dir = aiperf_core::model::metrics::phase_export_dir(artifact_dir, phase_id)
                .with_context(|| format!("resolving export directory for phase {phase_id:?}"))?;
            std::fs::create_dir_all(&export_dir).with_context(|| {
                format!("creating phase export directory {}", export_dir.display())
            })?;
            let phase_rel = export_dir
                .strip_prefix(artifact_dir)
                .unwrap_or(export_dir.as_path())
                .to_string_lossy()
                .replace('\\', "/");
            let stem = per_phase_cfg
                .genai_perf
                .stem
                .as_deref()
                .unwrap_or("profile_export_aiperf");
            for (key, extension, is_json) in [
                ("metrics_json", "json", true),
                ("metrics_csv", "csv", false),
            ] {
                if is_json
                    && !config.envelope.profile_contract.is_native()
                    && !config.metrics_json_enabled
                {
                    continue;
                }
                let mut export_config = per_phase_cfg.clone();
                export_config.genai_perf.json = is_json;
                export_config.genai_perf.csv = !is_json;
                match exporter
                    .export(&report, &export_dir, &export_config)
                    .with_context(|| format!("writing {key} for phase {phase_id:?}"))
                {
                    Ok(()) => artifacts.push((key, format!("{phase_rel}/{stem}.{extension}"))),
                    Err(error) => failures.push(error),
                }
            }
            if let Some(content) =
                crate::export::genai_perf::phase_gpu_telemetry_json(header, &report)
            {
                let path = export_dir.join("gpu_telemetry.json");
                match std::fs::write(&path, content)
                    .with_context(|| format!("writing {}", path.display()))
                {
                    Ok(()) => artifacts.push((
                        "gpu_telemetry_json",
                        format!("{phase_rel}/gpu_telemetry.json"),
                    )),
                    Err(error) => failures.push(error),
                }
            }
            if let Some((metrics, metadata)) = &input.server_metrics {
                let phase_report = NativeReport::from_outcome(
                    &input.metrics,
                    &RunOutcome {
                        server_metrics: metrics.clone(),
                        ..RunOutcome::default()
                    },
                );
                let content = crate::export::server_metrics::phase_server_metrics_json(
                    header,
                    &phase_report.server_metrics,
                    metadata,
                    Some(config.benchmark_id.as_str()),
                );
                let path = export_dir.join("server_metrics.json");
                match std::fs::write(&path, content)
                    .with_context(|| format!("writing {}", path.display()))
                {
                    Ok(()) => artifacts.push((
                        "server_metrics_json",
                        format!("{phase_rel}/server_metrics.json"),
                    )),
                    Err(error) => failures.push(error),
                }
            }
            Ok(())
        })();
        if let Err(error) = phase_result {
            failures.push(error.context(format!("exporting phase {phase_id:?}")));
        }
        let count = |tag| {
            input
                .metrics
                .finite_value(tag)
                .map_or(0, |value| value as u64)
        };
        manifest.push(PhaseManifestRuntimeEntry {
            phase_index: header.phase_index,
            profiling_index: header.profiling_index,
            phase_name: header.phase_name.clone(),
            phase_kind: match header.phase_kind.as_str() {
                "profiling" => "profiling",
                _ => "warmup",
            },
            start_ns: header.start_ns,
            end_ns: header.end_ns,
            was_cancelled: header.was_cancelled,
            successful_request_count: count(MetricTagId::RequestCount),
            error_request_count: count(MetricTagId::ErrorRequestCount),
            error_summary: input.errors.clone(),
            artifacts,
        });
    }
    if let Err(error) = write_phase_manifest_with_runtime(artifact_dir, &manifest) {
        failures.push(error.context("writing final phase manifest"));
    }
    // Unlike the oracle's non-exit-failing phase export warnings, native runs
    // remain fail-closed over incomplete artifacts, but only after every phase
    // and the authoritative manifest have been attempted.
    ensure!(
        failures.is_empty(),
        "phase artifact export failed: {}",
        failures
            .iter()
            .map(|error| format!("{error:#}"))
            .collect::<Vec<_>>()
            .join("; ")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_phase_json_honors_typed_policy_without_changing_csv_or_native() {
        use aiperf_core::model::report::profile_contract::ProfileArtifactContract;
        for contract in [
            ProfileArtifactContract::Native,
            ProfileArtifactContract::AgentX1_0_12,
        ] {
            for metrics_json_enabled in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let metrics = crate::metrics::accumulator::MetricsAccumulator::with_config(
                    aiperf_core::model::metrics::MetricsConfig::default(),
                )
                .summarize();
                let phases: Vec<_> = ["first", "second"]
                    .into_iter()
                    .enumerate()
                    .map(|(index, name)| PhaseBundleInput {
                        header: PhaseExportHeader {
                            phase_index: index,
                            profiling_index: Some(index),
                            phase_name: name.to_owned(),
                            phase_kind: "profiling".to_owned(),
                            start_ns: Some(index as i64),
                            end_ns: Some(index as i64 + 1),
                            was_cancelled: false,
                        },
                        metrics: metrics.clone(),
                        errors: Vec::new(),
                        server_metrics: None,
                        telemetry_failures: Vec::new(),
                        incomplete_reason: None,
                        branch_stats: None,
                    })
                    .collect();
                let mut envelope = aiperf_core::model::report::export_config::GenaiPerfEnvelope {
                    profile_contract: contract,
                    ..Default::default()
                };
                if !contract.is_native() && !metrics_json_enabled {
                    // Disabled JSON must not demand selected authoring context.
                    envelope.input_config = Some(
                        aiperf_core::model::report::export_config::ProjectedConfigView::new(
                            serde_json::json!({"unsupported_native_policy": true}),
                            Vec::new(),
                            aiperf_core::model::report::export_config::PROJECTED_CONFIG_LIMITS,
                        )
                        .unwrap(),
                    );
                }
                let config = PhaseBundleConfig {
                    visibility: MetricVisibility::default(),
                    metrics_json_enabled,
                    stem: None,
                    envelope,
                    run_origin_utc_ns: None,
                    benchmark_id: "phase-json-policy".to_owned(),
                    incomplete_reason: None,
                };
                let records = phase_profile_records(&phases, &config)
                    .unwrap()
                    .expect("multi-phase native records");
                assert_eq!(records.len(), 2);
                assert_eq!(records[0].phase_name, "first");
                assert_eq!(records[1].phase_name, "second");
                assert!(records[0].telemetry_results.is_none());
                write_phase_bundle(dir.path(), &phases, &config).unwrap();
                let manifest: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(dir.path().join("phase_manifest.json")).unwrap(),
                )
                .unwrap();
                let expected_json = contract.is_native() || metrics_json_enabled;
                for (index, name) in ["first", "second"].into_iter().enumerate() {
                    let json_path = format!("phases/{name}/profile_export_aiperf.json");
                    let csv_path = format!("phases/{name}/profile_export_aiperf.csv");
                    assert_eq!(dir.path().join(&json_path).is_file(), expected_json);
                    assert_eq!(
                        manifest["phases"][index].get("metrics_json").is_some(),
                        expected_json
                    );
                    if expected_json {
                        assert_eq!(manifest["phases"][index]["metrics_json"], json_path);
                        let summary: serde_json::Value = serde_json::from_slice(
                            &std::fs::read(dir.path().join(&json_path)).unwrap(),
                        )
                        .unwrap();
                        assert_eq!(
                            summary["schema_version"],
                            if contract.is_native() { "1.8" } else { "1.4" }
                        );
                    }
                    assert!(dir.path().join(&csv_path).is_file());
                    assert_eq!(manifest["phases"][index]["metrics_csv"], csv_path);
                }
                assert!(!dir.path().join("profile_export_aiperf.json").exists());
            }
        }
    }

    #[test]
    fn phase_local_incompleteness_preserves_prior_phase_and_global_topology_qualification() {
        for global_reason in [None, Some("partial worker topology")] {
            let dir = tempfile::tempdir().unwrap();
            let metrics = crate::metrics::accumulator::MetricsAccumulator::with_config(
                aiperf_core::model::metrics::MetricsConfig::default(),
            )
            .summarize();
            let phases = ["prior", "failed"]
                .into_iter()
                .enumerate()
                .map(|(index, name)| PhaseBundleInput {
                    header: PhaseExportHeader {
                        phase_index: index,
                        profiling_index: Some(index),
                        phase_name: name.into(),
                        phase_kind: "profiling".into(),
                        start_ns: Some(index as i64),
                        end_ns: Some(index as i64 + 1),
                        was_cancelled: false,
                    },
                    metrics: metrics.clone(),
                    errors: vec![],
                    server_metrics: None,
                    telemetry_failures: Vec::new(),
                    incomplete_reason: (index == 1).then(|| "execution refused".into()),
                    branch_stats: None,
                })
                .collect::<Vec<_>>();
            let defaults = ExportConfig::default();
            let config = PhaseBundleConfig {
                visibility: defaults.visibility,
                metrics_json_enabled: false,
                stem: None,
                envelope: defaults.genai_perf.envelope,
                run_origin_utc_ns: None,
                benchmark_id: "partial-phase".into(),
                incomplete_reason: global_reason.map(str::to_owned),
            };
            write_phase_bundle(dir.path(), &phases, &config).unwrap();
            for (index, name) in ["prior", "failed"].into_iter().enumerate() {
                let summary: serde_json::Value = serde_json::from_slice(
                    &std::fs::read(
                        dir.path()
                            .join(format!("phases/{name}/profile_export_aiperf.json")),
                    )
                    .unwrap(),
                )
                .unwrap();
                let expected = global_reason.or((index == 1).then_some("execution refused"));
                assert_eq!(summary["is_complete"], expected.is_none());
                assert_eq!(
                    summary
                        .get("incomplete_reason")
                        .and_then(serde_json::Value::as_str),
                    expected
                );
                assert_eq!(summary["was_cancelled"], false);
            }
            let singleton = tempfile::tempdir().unwrap();
            write_phase_bundle(singleton.path(), &phases[1..], &config).unwrap();
            assert!(!singleton.path().join("phase_manifest.json").exists());
            assert!(!singleton.path().join("phases").exists());
        }
    }

    #[test]
    fn phase_gpu_projections_retain_run_failure_groups() {
        let dir = tempfile::tempdir().unwrap();
        let metrics = crate::metrics::accumulator::MetricsAccumulator::with_config(
            aiperf_core::model::metrics::MetricsConfig::default(),
        )
        .summarize();
        let gpu_metrics = || {
            let mut summary = crate::metrics::accumulator::MetricsAccumulator::with_config(
                aiperf_core::model::metrics::MetricsConfig::default(),
            )
            .summarize();
            summary.sidecar_metrics.insert(
                "sm_clock".to_string(),
                aiperf_core::model::metrics::sidecar::SidecarMetric::new(
                    None,
                    vec![aiperf_core::model::metrics::sidecar::SidecarSeries {
                        labels: Some(BTreeMap::from([
                            ("gpu".to_string(), "0".to_string()),
                            ("gpu_uuid".to_string(), "GPU-A".to_string()),
                            ("model_name".to_string(), "NVIDIA H200".to_string()),
                        ])),
                        endpoint_url: Some("http://localhost:9400/metrics".to_string()),
                        stats: aiperf_core::model::metrics::sidecar::SidecarStats::Gauge(
                            aiperf_core::model::metrics::DistributionStats::empty("sm_clock"),
                        ),
                        timeslices: Vec::new(),
                    }],
                ),
            );
            summary
        };
        let status = ReportGpuTelemetryStatus {
            failures: vec![
                aiperf_core::model::report::report_output::ReportGpuTelemetryFailure {
                    endpoint: "http://localhost:9400/metrics".to_string(),
                    stage: "configure".to_string(),
                    reason: "source_unavailable".to_string(),
                    count: 2,
                    phase_index: None,
                },
            ],
            ..Default::default()
        };
        let phases: Vec<_> = ["first", "second"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| PhaseBundleInput {
                header: PhaseExportHeader {
                    phase_index: index,
                    profiling_index: Some(index),
                    phase_name: name.to_owned(),
                    phase_kind: "profiling".to_owned(),
                    start_ns: Some(index as i64),
                    end_ns: Some(index as i64 + 1),
                    was_cancelled: false,
                },
                metrics: if index == 0 {
                    gpu_metrics()
                } else {
                    metrics.clone()
                },
                errors: Vec::new(),
                server_metrics: None,
                telemetry_failures: status.failures.clone(),
                incomplete_reason: None,
                branch_stats: None,
            })
            .collect();
        let defaults = ExportConfig::default();
        let config = PhaseBundleConfig {
            visibility: defaults.visibility,
            metrics_json_enabled: true,
            stem: None,
            envelope: defaults.genai_perf.envelope,
            run_origin_utc_ns: None,
            benchmark_id: "phase-gpu-failures".into(),
            incomplete_reason: None,
        };
        let records = phase_profile_records(&phases, &config).unwrap().unwrap();
        assert_eq!(
            records[0].telemetry_results.as_ref().unwrap()["error_summary"][0]["count"],
            2
        );
        assert!(records[1].telemetry_results.is_none());
        write_phase_bundle(dir.path(), &phases, &config).unwrap();
        let payload: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("phases/first/gpu_telemetry.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(payload["data"]["error_summary"][0]["count"], 2);
        assert_eq!(
            payload["data"]["summary"]["endpoints_successful"],
            serde_json::json!(["http://localhost:9400/metrics"])
        );
        assert_eq!(
            payload["data"]["error_summary"][0]["error_details"]["type"],
            "GpuTelemetrySourceUnavailable"
        );
        assert!(!dir.path().join("phases/second/gpu_telemetry.json").exists());
    }

    /// A secret restored into a telemetry or server-metrics endpoint path is
    /// redacted from the inputs once, so neither the native phase records nor
    /// any `phases/` file written from the same inputs carries it, and two
    /// server-metrics endpoints differing only by the secret persist as one.
    #[test]
    fn redacted_phase_inputs_keep_restored_path_secrets_out_of_the_phase_bundle() {
        use aiperf_core::model::exchange::redact::SecretValues;
        use aiperf_core::model::metrics::sidecar::{SidecarSeries, SidecarStats};
        use aiperf_core::model::report::report_output::ReportServerMetricsEndpointInfo;
        const SECRET_A: &str = "tenant-path-secret-c41e";
        const SECRET_B: &str = "tenant-path-secret-d87f";
        let dcgm = format!("http://dcgm:9400/{SECRET_A}/metrics");
        let server = |secret: &str| format!("http://h:8000/v1/{secret}/metrics");
        let series = |endpoint: String, labels: &[(&str, &str)], name: &str| SidecarSeries {
            labels: Some(
                labels
                    .iter()
                    .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
                    .collect(),
            ),
            endpoint_url: Some(endpoint),
            stats: SidecarStats::Gauge(aiperf_core::model::metrics::DistributionStats::empty(name)),
            timeslices: Vec::new(),
        };
        let summary = || {
            crate::metrics::accumulator::MetricsAccumulator::with_config(
                aiperf_core::model::metrics::MetricsConfig::default(),
            )
            .summarize()
        };
        let mut gpu_metrics = summary();
        gpu_metrics.sidecar_metrics.insert(
            "sm_clock".to_owned(),
            SidecarMetric::new(
                None,
                vec![series(
                    dcgm.clone(),
                    &[("gpu", "0"), ("gpu_uuid", "GPU-A"), ("model_name", "H200")],
                    "sm_clock",
                )],
            ),
        );
        let info = |fetches: usize| ReportServerMetricsEndpointInfo {
            total_fetches: fetches,
            first_fetch_ns: 10,
            last_fetch_ns: 20,
            avg_fetch_latency_ms: 1.0,
            unique_updates: 2,
            first_update_ns: 10,
            last_update_ns: 20,
            duration_seconds: 0.0,
            avg_update_interval_ms: 0.0,
            median_update_interval_ms: None,
        };
        let server_metrics = (
            BTreeMap::from([(
                "kv_cache_usage".to_owned(),
                SidecarMetric::new(
                    None,
                    vec![
                        series(server(SECRET_A), &[("engine", "0")], "kv_cache_usage"),
                        series(server(SECRET_B), &[("engine", "1")], "kv_cache_usage"),
                    ],
                ),
            )]),
            ReportServerMetricsMetadata {
                endpoints_configured: vec![server(SECRET_A), server(SECRET_B)],
                endpoints_successful: vec![server(SECRET_A), server(SECRET_B)],
                endpoint_info: BTreeMap::from([
                    (server(SECRET_A), info(2)),
                    (server(SECRET_B), info(3)),
                ]),
                ..Default::default()
            },
        );
        let mut phases: Vec<_> = ["first", "second"]
            .into_iter()
            .enumerate()
            .map(|(index, name)| PhaseBundleInput {
                header: PhaseExportHeader {
                    phase_index: index,
                    profiling_index: Some(index),
                    phase_name: name.to_owned(),
                    phase_kind: "profiling".to_owned(),
                    start_ns: Some(index as i64),
                    end_ns: Some(index as i64 + 1),
                    was_cancelled: false,
                },
                metrics: if index == 0 {
                    gpu_metrics.clone()
                } else {
                    summary()
                },
                errors: Vec::new(),
                server_metrics: (index == 0).then(|| server_metrics.clone()),
                telemetry_failures: vec![ReportGpuTelemetryFailure::once(
                    dcgm.clone(),
                    "fetch",
                    "timeout",
                )],
                incomplete_reason: None,
                branch_stats: None,
            })
            .collect();
        let secrets = SecretValues::new([SECRET_A.to_owned(), SECRET_B.to_owned()]);
        for phase in &mut phases {
            phase.redact_secret_values(&secrets);
        }
        let defaults = ExportConfig::default();
        let config = PhaseBundleConfig {
            visibility: defaults.visibility,
            metrics_json_enabled: true,
            stem: None,
            envelope: defaults.genai_perf.envelope,
            run_origin_utc_ns: None,
            benchmark_id: "phase-redaction".into(),
            incomplete_reason: None,
        };
        let records = phase_profile_records(&phases, &config).unwrap().unwrap();
        let rendered = serde_json::to_string(&records).unwrap();
        assert!(
            !rendered.contains(SECRET_A) && !rendered.contains(SECRET_B),
            "{rendered}"
        );

        let dir = tempfile::tempdir().unwrap();
        write_phase_bundle(dir.path(), &phases, &config).unwrap();
        let mut pending = vec![dir.path().to_path_buf()];
        let mut files = 0;
        while let Some(path) = pending.pop() {
            if path.is_dir() {
                pending.extend(
                    std::fs::read_dir(&path)
                        .unwrap()
                        .map(|entry| entry.unwrap().path()),
                );
                continue;
            }
            files += 1;
            let bytes = std::fs::read(&path).unwrap();
            let text = String::from_utf8_lossy(&bytes);
            assert!(
                !text.contains(SECRET_A) && !text.contains(SECRET_B),
                "{} keeps a restored secret:\n{text}",
                path.display()
            );
        }
        assert!(files > 0, "the bundle wrote no files");
        let payload: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("phases/first/server_metrics.json")).unwrap(),
        )
        .unwrap();
        let endpoints = payload["data"]["endpoint_summaries"].as_object().unwrap();
        assert_eq!(endpoints.len(), 1, "{endpoints:?}");
        let endpoint = endpoints.values().next().unwrap();
        assert_eq!(endpoint["info"]["total_fetches"], 5);
        assert_eq!(
            payload["data"]["endpoints_successful"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let gpu: serde_json::Value = serde_json::from_slice(
            &std::fs::read(dir.path().join("phases/first/gpu_telemetry.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(gpu["data"]["error_summary"][0]["count"], 1);
    }

    /// Each per-phase summary carries its own `branch_stats` (AgentX 1.1
    /// `exporters/exporter_manager.py:310-323`); a phase without a
    /// snapshot keeps the key absent.
    #[test]
    fn phase_summary_carries_its_own_branch_stats() {
        let dir = tempfile::tempdir().unwrap();
        let metrics = crate::metrics::accumulator::MetricsAccumulator::with_config(
            aiperf_core::model::metrics::MetricsConfig::default(),
        )
        .summarize();
        let warmup_stats = BranchStats {
            children_spawned: 2,
            children_completed: 1,
            children_truncated: 1,
            ..BranchStats::default()
        };
        let phases = [
            ("warmup", "warmup", Some(warmup_stats)),
            ("profiling", "profiling", None),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (name, kind, branch_stats))| PhaseBundleInput {
            header: PhaseExportHeader {
                phase_index: index,
                profiling_index: (kind == "profiling").then_some(0),
                phase_name: name.into(),
                phase_kind: kind.into(),
                start_ns: Some(index as i64),
                end_ns: Some(index as i64 + 1),
                was_cancelled: false,
            },
            metrics: metrics.clone(),
            errors: vec![],
            server_metrics: None,
            telemetry_failures: Vec::new(),
            incomplete_reason: None,
            branch_stats,
        })
        .collect::<Vec<_>>();
        let defaults = ExportConfig::default();
        let config = PhaseBundleConfig {
            visibility: defaults.visibility,
            metrics_json_enabled: true,
            stem: None,
            envelope: defaults.genai_perf.envelope,
            run_origin_utc_ns: None,
            benchmark_id: "phase-branch-stats".into(),
            incomplete_reason: None,
        };
        write_phase_bundle(dir.path(), &phases, &config).unwrap();
        let summary = |name: &str| -> serde_json::Value {
            serde_json::from_slice(
                &std::fs::read(
                    dir.path()
                        .join(format!("phases/{name}/profile_export_aiperf.json")),
                )
                .unwrap(),
            )
            .unwrap()
        };
        assert_eq!(
            summary("warmup")["branch_stats"],
            serde_json::json!({
                "children_spawned": 2,
                "children_completed": 1,
                "children_errored": 0,
                "children_truncated": 1,
                "children_delayed": 0,
                "parents_suspended": 0,
                "parents_resumed": 0,
                "parents_failed_due_to_child_error": 0,
                "joins_suppressed": 0,
                "joins_abandoned": 0,
                "graphs_admitted": 0,
                "graphs_completed_to_end": 0,
            })
        );
        assert!(summary("profiling").get("branch_stats").is_none());
    }

    #[test]
    fn runtime_phase_manifest_matches_the_oracle_entry_shape() {
        let dir =
            std::env::temp_dir().join(format!("aiperf-phase-manifest-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let entry =
            |phase_index: usize, name: &str, kind: &'static str| PhaseManifestRuntimeEntry {
                phase_index,
                profiling_index: (kind == "profiling").then_some(0),
                phase_name: name.to_string(),
                phase_kind: kind,
                start_ns: Some(10),
                end_ns: Some(20),
                was_cancelled: false,
                successful_request_count: 7,
                error_request_count: 2,
                error_summary: Vec::new(),
                artifacts: vec![
                    (
                        "metrics_json",
                        format!("phases/{name}/profile_export_aiperf.json"),
                    ),
                    (
                        "metrics_csv",
                        format!("phases/{name}/profile_export_aiperf.csv"),
                    ),
                ],
            };
        // A lone phase, named or canonical, writes no manifest: the oracle
        // builds no phase results for a single concrete phase.
        write_phase_manifest_with_runtime(&dir, &[entry(0, "ramp-proof", "profiling")]).unwrap();
        assert!(!dir.join("phase_manifest.json").exists());
        write_phase_manifest_with_runtime(&dir, &[entry(0, "profiling", "profiling")]).unwrap();
        assert!(!dir.join("phase_manifest.json").exists());

        write_phase_manifest_with_runtime(
            &dir,
            &[
                entry(0, "warmup", "warmup"),
                entry(1, "profiling", "profiling"),
            ],
        )
        .unwrap();
        let text = std::fs::read_to_string(dir.join("phase_manifest.json")).unwrap();
        assert!(text.ends_with("}\n"), "{text}");
        let value: serde_json::Value = serde_json::from_str(&text).unwrap();
        let warmup = value["phases"][0].as_object().unwrap();
        assert_eq!(
            warmup.keys().map(String::as_str).collect::<Vec<_>>(),
            [
                "end_ns",
                "error_request_count",
                "error_summary",
                "metrics_csv",
                "metrics_json",
                "phase_index",
                "phase_kind",
                "phase_name",
                "profiling_index",
                "start_ns",
                "successful_request_count",
                "total_request_count",
                "was_cancelled",
            ]
        );
        assert_eq!(warmup["profiling_index"], serde_json::Value::Null);
        assert_eq!(warmup["total_request_count"], 9);
        assert_eq!(value["phases"][1]["profiling_index"], 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The manifest's error items are the oracle's plain
    /// `ErrorDetailsCount.model_dump(mode="json")`: every `ErrorDetails` key
    /// present with explicit nulls (including the absent `details`), keys
    /// sorted, first-seen causal metadata retained.
    #[test]
    fn runtime_phase_manifest_error_items_are_the_oracle_plain_dump() {
        let dir = std::env::temp_dir().join(format!(
            "aiperf-phase-manifest-errors-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let entry = |phase_index: usize, name: &str, kind: &'static str, errors| {
            PhaseManifestRuntimeEntry {
                phase_index,
                profiling_index: (kind == "profiling").then_some(0),
                phase_name: name.to_string(),
                phase_kind: kind,
                start_ns: Some(10),
                end_ns: Some(20),
                was_cancelled: false,
                successful_request_count: 7,
                error_request_count: 2,
                error_summary: errors,
                artifacts: Vec::new(),
            }
        };
        write_phase_manifest_with_runtime(
            &dir,
            &[
                entry(0, "warmup", "warmup", Vec::new()),
                entry(
                    1,
                    "profiling",
                    "profiling",
                    vec![
                        ReportError {
                            projection_parts: Vec::new(),
                            code: Some(500),
                            error_type: "HttpError".to_owned(),
                            message: "inference server failed".to_owned(),
                            count: 2,
                            cause: Some("TcpConnectFailure('connection refused')".to_owned()),
                            cause_chain: Some(vec!["HttpError".to_owned()]),
                        },
                        ReportError {
                            projection_parts: Vec::new(),
                            code: None,
                            error_type: "NativeRequestError".to_owned(),
                            message: "request failed".to_owned(),
                            count: 1,
                            cause: None,
                            cause_chain: None,
                        },
                    ],
                ),
            ],
        )
        .unwrap();
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("phase_manifest.json")).unwrap())
                .unwrap();
        let errors = &value["phases"][1]["error_summary"];
        assert_eq!(
            errors,
            &serde_json::json!([
                {"count": 2, "error_details": {
                    "cause": "TcpConnectFailure('connection refused')",
                    "cause_chain": ["HttpError"], "code": 500, "details": null,
                    "message": "inference server failed", "type": "HttpError"}},
                {"count": 1, "error_details": {
                    "cause": null, "cause_chain": null, "code": null, "details": null,
                    "message": "request failed", "type": "NativeRequestError"}},
            ])
        );
        assert_eq!(
            errors[0]["error_details"]
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            ["cause", "cause_chain", "code", "details", "message", "type"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The native manifest bytes equal the executed oracle's
    /// `orjson.dumps(..., OPT_INDENT_2 | OPT_SORT_KEYS) + b"\n"` output for
    /// the same inputs.
    /// This is a raw-byte comparison, not a parsed-key one.
    #[test]
    fn runtime_manifest_matches_the_oracle_capture_bytes() {
        let dir = std::env::temp_dir().join(format!(
            "aiperf-phase-manifest-oracle-bytes-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let contract: serde_json::Value = serde_json::from_str(include_str!(
            "../../../results/tests/metrics/fixtures/export_stats_oracle_contract.json"
        ))
        .unwrap();
        let oracle_text = contract["phase_manifest"]["file_text"].as_str().unwrap();
        let entry =
            |phase_index: usize,
             name: &str,
             kind: &'static str,
             (start_ns, end_ns): (i64, i64),
             (successful, errors): (u64, u64),
             error_summary: Vec<ReportError>| PhaseManifestRuntimeEntry {
                phase_index,
                profiling_index: (kind == "profiling").then_some(0),
                phase_name: name.to_string(),
                phase_kind: kind,
                start_ns: Some(start_ns),
                end_ns: Some(end_ns),
                was_cancelled: false,
                successful_request_count: successful,
                error_request_count: errors,
                error_summary,
                artifacts: vec![
                    (
                        "metrics_json",
                        format!("phases/{name}/profile_export_aiperf.json"),
                    ),
                    (
                        "metrics_csv",
                        format!("phases/{name}/profile_export_aiperf.csv"),
                    ),
                ],
            };
        write_phase_manifest_with_runtime(
            &dir,
            &[
                entry(
                    0,
                    "warmup",
                    "warmup",
                    (1_000_000_000, 1_900_000_000),
                    (2, 0),
                    Vec::new(),
                ),
                entry(
                    1,
                    "profiling",
                    "profiling",
                    (1_900_000_000, 2_500_000_000),
                    (3, 2),
                    vec![ReportError {
                        projection_parts: Vec::new(),
                        code: Some(500),
                        error_type: "FixtureHTTPError".to_owned(),
                        message: "api_key=sk-fixture-credential status 500".to_owned(),
                        count: 2,
                        cause: None,
                        cause_chain: None,
                    }],
                ),
            ],
        )
        .unwrap();
        let native_text = std::fs::read_to_string(dir.join("phase_manifest.json")).unwrap();
        assert_eq!(native_text, oracle_text);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
