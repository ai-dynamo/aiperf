// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AIPerf exporter plane — JSON, CSV, console, timeslice, server-metrics, and
//! genai-perf sinks, plus shared helpers and the exporter registry.
//!
//! Heavy exporters (OTLP, MLflow, W&B, Parquet) live in submodules of this
//! module — `otel`, `mlflow` and `wandb` behind their Cargo
//! features, and `parquet` unconditionally.
//!
//! The runner commits the authoritative native-v2 report (`aiperf_engine::runtime::report`) and
//! then hands the finalized [`aiperf_core::model::metrics::NativeReport`] to this plane, which fans it out to
//! a set of [`Exporter`] impls behind one trait.
//!
//! # The seam (extend here)
//! Every output destination implements [`Exporter`] and is registered by
//! [`ExporterRegistry::register_builtins`]. Each optional destination is behind
//! its own Cargo feature; a feature-off exporter is simply unregistered.
//!
//! # Failure discipline
//! Exporters are isolated after the authoritative report is committed and never
//! short-circuit sibling sinks. Primary local failures affect the terminal run
//! status; advisory network failures remain diagnostic-only.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, LazyLock};

use aiperf_core::model::metrics::catalog::{CATALOG, MetricFlags, MetricSpec};
use aiperf_core::model::report::report_output::SummarySeries;
use aiperf_core::model::report::report_output::finite_guarded;
use aiperf_core::model::report::report_output::nonfinite_passthrough;
use aiperf_core::model::report::report_output::summary_series;
use aiperf_core::model::report::report_view::ReportView;
use aiperf_core::registry::registry_id::DuplicateName;
use aiperf_core::registry::registry_id::RegistryId;

use crate::report::model::exporter::Exporter;
use crate::report::model::exporter::ExporterFailurePolicy;
use crate::report::model::exporter::ExporterOutcome;
use crate::report::model::exporter::ExporterRegistrationError;
use crate::report::model::exporter::ExporterRegistrySink;
use aiperf_core::model::report::export_config::ExportConfig;

/// Build the CRLF-terminated writer shared by the export-plane CSV sinks and
/// the speed-bench report.
///
/// Artifacts written through this writer are RFC-4180 CRLF-terminated
/// regardless of host platform, so a run's artifacts are byte-identical
/// everywhere. Every `Exporter` plugin in the export plane that emits CSV
/// builds its writer here rather than configuring `csv` itself.
///
/// This is not a repository-wide CSV dialect guarantee. `profile_export_records.csv`
/// (`aiperf-results`), the eval report CSV
/// (`aiperf_eval::model::report::render`), and the replay metrics CSV
/// (the replay exporter) are LF-terminated and escape their own fields.
/// `eval replay-compare --format csv`
/// (the binary's eval `replay` module) is LF-terminated but does not escape:
/// it interpolates each cell into its row with `format!`, so a family, metric or
/// annotation label carrying the delimiter would split that row. Its values are
/// internally generated names today.
///
/// This function is also the single owner of the quoting rule for the sinks
/// that build through it: a field is quoted exactly when it contains the
/// delimiter, a double quote, or a line break, and a quote inside a quoted
/// field is doubled. That is `csv`'s `QuoteStyle::Necessary`, which matches
/// Python AIPerf's `csv.writer` default. Callers pass every cell — including
/// row and column names drawn from user-authored data — through `write_record`
/// and never assemble a record by hand, so a name carrying a comma cannot split
/// a cell or shift the columns that follow it.
pub fn crlf_csv_writer<W: std::io::Write>(writer: W) -> csv::Writer<W> {
    csv::WriterBuilder::new()
        .terminator(csv::Terminator::CRLF)
        .quote_style(csv::QuoteStyle::Necessary)
        .from_writer(writer)
}

/// [`crlf_csv_writer`] for artifacts whose records have unequal widths.
///
/// The terminator and quoting rule are identical; only `csv`'s header-width
/// check is relaxed, for a file that appends a differently shaped summary block
/// after its table. It exists so that relaxation does not become a second place
/// that configures the dialect.
pub fn crlf_csv_writer_flexible<W: std::io::Write>(writer: W) -> csv::Writer<W> {
    csv::WriterBuilder::new()
        .terminator(csv::Terminator::CRLF)
        .quote_style(csv::QuoteStyle::Necessary)
        .flexible(true)
        .from_writer(writer)
}

/// Catalog entries indexed by metric id, built once.
///
/// `CATALOG` is a fixed array, so a linear `find` per lookup is O(metrics x
/// catalog) on every artifact pass. Metric ids are unique, so the index
/// resolves exactly the entry `find` would return.
static CATALOG_BY_ID: LazyLock<HashMap<&'static str, &'static MetricSpec>> =
    LazyLock::new(|| CATALOG.iter().map(|spec| (spec.def.id, spec)).collect());

/// The catalog entry registered under `id`, if any.
pub(crate) fn catalog_spec(id: &str) -> Option<&'static MetricSpec> {
    CATALOG_BY_ID.get(id).copied()
}

/// Whether a tag names a genuine error-adjusted latency rather than merely a
/// custom metric with an `adj_` prefix. The parent population either includes
/// failed requests or is the separately admission-masked effective latency.
pub(crate) fn is_error_adjusted_latency(tag: &str) -> bool {
    tag.strip_prefix("adj_").is_some_and(|parent| {
        catalog_spec(parent).is_some_and(|spec| {
            spec.flags
                .contains(MetricFlags::PERCENTILE_INCLUDES_FAILED_REQUESTS)
                || spec.def.id == "effective_latency"
        })
    })
}

/// Whether a registered metric is hidden from summary artifacts by the run's
/// developer visibility, mirroring Python's `_filter_hidden_metrics`: an
/// INTERNAL metric without the SUMMARY_VISIBLE classification appears only
/// when the run admits internal metrics, and an EXPERIMENTAL metric only when
/// experimental metrics are admitted. Tags outside the catalog carry no flags
/// and are always shown.
pub(crate) fn is_hidden_metric(
    tag: &str,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
) -> bool {
    catalog_spec(tag).is_some_and(|spec| spec.flags.summary_hidden(visibility))
}

/// Timeslice gate: stricter than [`is_hidden_metric`] — the oracle derives its
/// run-scoped INTERNAL latencies only for the overall summary, so at default
/// visibility per-slice surfaces exclude every INTERNAL metric regardless of
/// `SUMMARY_VISIBLE` (`MetricFlags::timeslice_hidden`).
/// Developer visibility admits INTERNAL metrics per slice.
pub(crate) fn is_hidden_timeslice_metric(
    tag: &str,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
) -> bool {
    catalog_spec(tag).is_some_and(|spec| spec.flags.timeslice_hidden(visibility))
}

/// Package handle applying every exporter declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinExporters;

/// Private marker selecting this crate's exporter registrations.
struct BuiltinExportersMarker;

impl BuiltinExporters {
    /// Apply this crate's exporter registrations to `registry`.
    pub fn apply<R>(
        registry: &mut R,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError>
    where
        R: crate::report::model::exporter::ExporterRegistrySink + Clone,
    {
        crate::report::model::exporter::apply_exporter_bundle::<BuiltinExportersMarker, R>(registry)
    }
}

#[cfg(test)]
use aiperf_core::fsio::test_util as fixture_archive;

/// Temporary-file family of the accuracy CSV/JSONL atomic publications
/// (`.accuracy-artifact.<pid>.<seq>.tmp`).
pub(crate) const ACCURACY_TEMPORARY_PREFIX: &str = ".accuracy-artifact";

pub mod accuracy_console;
pub mod accuracy_csv;
pub mod accuracy_jsonl;
pub mod aggregate_sweep;
pub mod analysis_html;
pub mod analysis_txt;
pub mod capture;
pub mod console_txt;
pub mod dataset_analysis;
pub mod genai_perf;
pub mod run_export;
pub mod selected_summary;
pub use genai_perf::summary_observation;
pub mod aggregate_collated;
pub mod aggregate_confidence;
pub mod phase_bundle;
// The feature-gated network sinks and the always-on Parquet sink.
use crate::export::parquet::ParquetExporters;
#[cfg(feature = "mlflow")]
pub mod mlflow;
#[cfg(feature = "otel")]
pub mod otel;
pub mod parquet;
pub mod server_metrics;
pub mod sweep_table;
pub mod timeslice;
#[cfg(feature = "wandb")]
pub mod wandb;

/// One exporter plus its explicit emit-order key.
#[derive(Clone)]
struct OrderedExporter {
    /// Display name captured during registration.
    display_name: String,
    /// Registration callback failure, if identity capture panicked.
    registration_error: Option<String>,
    /// Ascending sort key; ties break on the registration identity for
    /// determinism.
    order: u32,
    /// Shared thread-safe (`Arc<… + Send + Sync>`) so the registry stays [`Clone`]
    /// (which the transactional staging of the enclosing `aiperf_engine::runtime::extensions::AIPerfRegistry`
    /// requires) and keeps that aggregate `Send + Sync` alongside its transport /
    /// workload factories; the exporters themselves are stateless.
    exporter: Arc<dyn Exporter + Send + Sync>,
}

/// One exporter snapshot captured before running any report callbacks.
///
/// The descriptor owns the callback-derived identity and policy so ordering,
/// execution, and terminal classification all consume the same isolated facts.
struct ExporterDescriptor<'a> {
    order: u32,
    registration_id: RegistryId,
    descriptor_id: String,
    failure_policy: ExporterFailurePolicy,
    callback_error: Option<String>,
    exporter: &'a (dyn Exporter + Send + Sync),
}

/// Name-keyed, explicitly ordered registry of report exporters.
///
/// The emit order is LOAD-BEARING: local-file writers must run before network
/// uploaders so an uploaded artifact bundle observes the on-disk files. Each
/// entry therefore carries an explicit `order` key that decouples registration
/// order from emit order — a later extension can slot a sink into the correct
/// band without depending on insertion position. Names are unique (keyed by
/// [`Exporter::name`]); a duplicate registration is rejected.
///
/// [`Clone`] (via shared `Arc` exporters) so it can be a field of the
/// transactionally staged `aiperf_engine::runtime::extensions::AIPerfRegistry`,
/// which the `BuiltinExportersExtension` populates.
#[derive(Clone)]
pub struct ExporterRegistry {
    entries: BTreeMap<RegistryId, OrderedExporter>,
}

impl ExporterRegistry {
    /// Construct an empty registry.
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Register one exporter under `order`, rejecting a name already present.
    ///
    /// Lower `order` values emit first; ties break on [`Exporter::name`].
    pub fn register(
        &mut self,
        order: u32,
        exporter: Arc<dyn Exporter + Send + Sync>,
    ) -> Result<(), DuplicateName> {
        let (name, registration_error) =
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                exporter.name().to_owned()
            })) {
                Ok(name) => (name, None),
                Err(payload) => {
                    let panic_message = panic_payload_message(payload.as_ref());
                    let (fallback, _) = self.fallback_exporter_id();
                    tracing::error!(
                        exporter = %fallback,
                        panic = %panic_message,
                        "exporter name callback panicked during registration; using fallback ID"
                    );
                    (
                        fallback,
                        Some(format!(
                            "exporter panicked in name callback: {panic_message}"
                        )),
                    )
                }
            };
        // An exporter whose name normalizes to an empty identifier registers
        // under a fallback ID with a recorded error, like a panicking name.
        let (id, name, registration_error) = match RegistryId::new(&name) {
            Ok(id) => (id, name, registration_error),
            Err(error) => {
                let (fallback, id) = self.fallback_exporter_id();
                tracing::error!(
                    exporter = %fallback,
                    %error,
                    "exporter reported an invalid name during registration; using fallback ID"
                );
                (
                    id,
                    fallback,
                    Some(format!("exporter reported an invalid name: {error}")),
                )
            }
        };
        self.register_named(order, exporter, id, name, registration_error)
    }

    /// The first `exporter_<n>` identifier not yet registered, from the
    /// current entry count upward.
    #[expect(
        clippy::expect_used,
        reason = "invariant: `exporter_<n>` never normalizes to the empty string, the \
                  only identifier RegistryId rejects"
    )]
    fn fallback_exporter_id(&self) -> (String, RegistryId) {
        let mut index = self.entries.len();
        loop {
            let fallback = format!("exporter_{index}");
            let id = RegistryId::new(&fallback).expect("exporter_<n> is a valid identifier");
            if !self.entries.contains_key(&id) {
                return (fallback, id);
            }
            index += 1;
        }
    }

    fn register_named(
        &mut self,
        order: u32,
        exporter: Arc<dyn Exporter + Send + Sync>,
        id: RegistryId,
        name: String,
        registration_error: Option<String>,
    ) -> Result<(), DuplicateName> {
        if self.entries.contains_key(&id) {
            return Err(DuplicateName(name));
        }
        self.entries.insert(
            id.clone(),
            OrderedExporter {
                display_name: name,
                registration_error,
                order,
                exporter,
            },
        );
        Ok(())
    }

    /// Populate the native exporter set into this registry in canonical emit
    /// order: local-file writers first, then network uploaders.
    ///
    /// The Parquet sink is always registered; each network uploader (MLflow,
    /// W&B) is behind its own feature. A feature-off exporter is
    /// simply unregistered, and selecting it fails closed at validation rather
    /// than producing a run that silently emits nothing.
    pub fn register_builtins(&mut self) -> Result<(), ExporterRegistrationError> {
        let mut staged = self.clone();
        BuiltinExporters::apply(&mut staged)?;
        ParquetExporters::apply(&mut staged)?;
        #[cfg(feature = "mlflow")]
        mlflow::MlflowExporters::apply(&mut staged)?;
        #[cfg(feature = "wandb")]
        wandb::WandbExporters::apply(&mut staged)?;
        *self = staged;
        Ok(())
    }

    /// Iterate registered capability identifiers in canonical emit order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|id| id.as_str())
    }

    /// Construct the native exporter set, in canonical emit order.
    ///
    /// # Errors
    ///
    /// Returns the registration error when a built-in declaration is invalid
    /// or two built-ins share an identifier.
    pub fn with_builtin_exporters() -> Result<Self, ExporterRegistrationError> {
        let mut registry = Self::new();
        registry.register_builtins()?;
        Ok(registry)
    }

    /// Exporters in emit order: ascending `order`, then registration identity
    /// as the deterministic tie-break.
    pub fn iter(&self) -> impl Iterator<Item = &dyn Exporter> {
        let ordered = self.ordered_entries();
        ordered
            .into_iter()
            .map(|(_, entry)| entry.exporter.as_ref() as &dyn Exporter)
    }

    fn ordered_entries(&self) -> Vec<(&RegistryId, &OrderedExporter)> {
        let mut ordered: Vec<(&RegistryId, &OrderedExporter)> = self.entries.iter().collect();
        ordered.sort_by(|(left_id, left), (right_id, right)| {
            left.order
                .cmp(&right.order)
                .then_with(|| left_id.cmp(right_id))
        });
        ordered
    }

    fn descriptors(&self) -> Vec<ExporterDescriptor<'_>> {
        let mut descriptors = self
            .ordered_entries()
            .into_iter()
            .map(|(registered_id, entry)| {
                let mut callback_error = entry.registration_error.clone();
                let failure_policy =
                    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        entry.exporter.failure_policy()
                    })) {
                        Ok(policy) => policy,
                        Err(payload) => {
                            let error = format!(
                                "exporter panicked in failure_policy callback: {}",
                                panic_payload_message(payload.as_ref())
                            );
                            if let Some(existing) = callback_error.as_mut() {
                                existing.push_str("; ");
                                existing.push_str(&error);
                            } else {
                                callback_error = Some(error);
                            }
                            ExporterFailurePolicy::PrimaryLocal
                        }
                    };
                ExporterDescriptor {
                    order: entry.order,
                    registration_id: (*registered_id).clone(),
                    descriptor_id: entry.display_name.clone(),
                    failure_policy,
                    callback_error,
                    exporter: entry.exporter.as_ref(),
                }
            })
            .collect::<Vec<_>>();
        descriptors.sort_by(|left, right| {
            left.order
                .cmp(&right.order)
                .then_with(|| left.registration_id.cmp(&right.registration_id))
        });
        descriptors
    }

    /// Run every enabled exporter over the finalized report in emit order.
    /// Export failures are isolated and returned to the caller for policy
    /// classification; the committed native-v2 report is never revisited.
    ///
    /// Prefer [`Self::run_collect`] when the caller needs the per-descriptor
    /// detail rather than just the success count.
    pub fn run(&self, report: &dyn ReportView, artifact_dir: &Path, cfg: &ExportConfig) -> usize {
        self.run_collect(report, artifact_dir, cfg)
            .iter()
            .filter(|outcome| outcome.success)
            .count()
    }

    /// Run every enabled exporter in emit order and return one
    /// [`ExporterOutcome`] per descriptor that ran.
    ///
    /// The order of the returned vector is exactly [`Self::iter`] order, so it is
    /// deterministic across runs and independent of registration order. A
    /// failing exporter is recorded and the runner continues to the next one;
    /// the committed native-v2 report is never revisited, whatever the outcomes
    /// say.
    pub fn run_collect(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> Vec<ExporterOutcome> {
        let mut outcomes = Vec::new();
        for descriptor in self.descriptors() {
            let ExporterDescriptor {
                registration_id,
                descriptor_id,
                failure_policy,
                callback_error,
                exporter,
                ..
            } = descriptor;
            if let Some(error_message) = callback_error {
                tracing::error!(
                    registration_id = %registration_id,
                    exporter = %descriptor_id,
                    error = %error_message,
                    "exporter descriptor callback failed; continuing with sibling exporters"
                );
                outcomes.push(ExporterOutcome {
                    registration_id,
                    descriptor_id,
                    failure_policy,
                    success: false,
                    error_message: Some(error_message),
                    file_exports: Vec::new(),
                });
                continue;
            }
            // Announcements are the oracle's `get_exported_file_infos`: a
            // function of configuration and data availability, kept whatever
            // the export itself does.
            let announced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                exporter
                    .enabled(cfg)
                    .then(|| exporter.announced_files(report, cfg))
            }));
            let (file_exports, callback_result) = match announced {
                Err(payload) => (Vec::new(), Err(payload)),
                Ok(None) => continue,
                Ok(Some(file_exports)) => {
                    let exported = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        exporter.export(report, artifact_dir, cfg)
                    }));
                    (file_exports, exported)
                }
            };
            let outcome = match callback_result {
                Err(payload) => {
                    let panic_message = panic_payload_message(payload.as_ref());
                    tracing::error!(
                        registration_id = %registration_id,
                        exporter = %descriptor_id,
                        panic = %panic_message,
                        "exporter callback panicked; continuing with sibling exporters"
                    );
                    ExporterOutcome {
                        registration_id: registration_id.clone(),
                        descriptor_id,
                        failure_policy,
                        success: false,
                        error_message: Some(format!("exporter panicked: {panic_message}")),
                        file_exports,
                    }
                }
                Ok(Ok(())) => {
                    // Registration bookkeeping is internal detail:
                    // for built-ins both ids coincide, and user-facing
                    // artifacts name themselves where they are written.
                    tracing::debug!(
                        registration_id = %registration_id,
                        exporter = %descriptor_id,
                        "exporter complete"
                    );
                    ExporterOutcome {
                        registration_id: registration_id.clone(),
                        descriptor_id,
                        failure_policy,
                        success: true,
                        error_message: None,
                        file_exports,
                    }
                }
                Ok(Err(error)) => {
                    tracing::warn!(
                        registration_id = %registration_id,
                        exporter = %descriptor_id,
                        "exporter failed (native-v2 report is unaffected): {error:#}"
                    );
                    ExporterOutcome {
                        registration_id: registration_id.clone(),
                        descriptor_id,
                        failure_policy,
                        success: false,
                        error_message: Some(format!("{error:#}")),
                        file_exports,
                    }
                }
            };
            outcomes.push(outcome);
        }
        outcomes
    }

    /// Return failed load-bearing local exporters in deterministic emit order.
    pub fn failed_primary_exporters(&self, outcomes: &[ExporterOutcome]) -> Vec<String> {
        outcomes
            .iter()
            .filter(|outcome| {
                !outcome.success && outcome.failure_policy == ExporterFailurePolicy::PrimaryLocal
            })
            .map(|outcome| outcome.registration_id.as_str().to_owned())
            .collect()
    }
}

fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|message| (*message).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic payload".to_owned())
}

impl ExporterRegistrySink for ExporterRegistry {
    fn register_declared_exporter(
        &mut self,
        declared_id: &str,
        emit_order: u32,
        exporter: Arc<dyn Exporter + Send + Sync>,
    ) -> Result<(), ExporterRegistrationError> {
        let declared = RegistryId::new(declared_id).map_err(|_| {
            ExporterRegistrationError::Validation(format!(
                "invalid declared exporter ID {declared_id:?}"
            ))
        })?;
        let actual_name =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| exporter.name().to_owned()))
                .map_err(|payload| {
                ExporterRegistrationError::InvalidConstructedId(format!(
                    "<panic: {}>",
                    panic_payload_message(payload.as_ref())
                ))
            })?;
        let actual = match RegistryId::new(&actual_name) {
            Ok(actual) => actual,
            Err(_) => {
                return Err(ExporterRegistrationError::InvalidConstructedId(actual_name));
            }
        };
        if declared != actual {
            return Err(ExporterRegistrationError::IdentityMismatch { declared, actual });
        }
        self.register_named(emit_order, exporter, actual, actual_name, None)?;
        Ok(())
    }
}

impl Default for ExporterRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::report::model::exporter::FileExport;
    use crate::report::model::exporter::FileExportOrder;
    use aiperf_core::model::metrics::NativeReport;

    #[test]
    fn csv_rows_are_crlf_terminated() {
        let mut writer = crlf_csv_writer(Vec::new());
        writer.write_record(["a", "b"]).expect("write record");
        let written = writer.into_inner().expect("flush");
        assert_eq!(written, b"a,b\r\n");
    }

    /// [`crlf_csv_writer_flexible`] inherits the dialect by construction, and
    /// `profile_export_aiperf_sweep.csv` depends on it, so pin the property
    /// here rather than trusting the copy. A bare `\r` is quoted as well as a
    /// `\n`: under a CRLF terminator `csv-core` treats either byte as a line
    /// break, so a reader would otherwise see a field's own `\r` as a record
    /// end.
    #[test]
    fn flexible_writer_shares_the_terminator_and_quoting_rule() {
        let mut writer = crlf_csv_writer_flexible(Vec::new());
        writer
            .write_record([
                "plain",
                "with,comma",
                "with \"quote\"",
                "with\rcarriage return",
                "with\nline break",
            ])
            .expect("write record");
        let written = writer.into_inner().expect("flush");
        assert_eq!(
            written,
            b"plain,\"with,comma\",\"with \"\"quote\"\"\",\"with\rcarriage return\",\"with\nline break\"\r\n"
        );
    }

    /// The one quoting rule every sink built through this writer inherits: a
    /// field is quoted only when it carries the delimiter, a double quote, or a
    /// line break, and a quote inside a quoted field is doubled. A plain field
    /// stays byte-identical, so adding the rule did not restyle existing
    /// artifacts.
    #[test]
    fn csv_quoting_rule_covers_delimiter_quote_and_line_break_only() {
        let mut writer = crlf_csv_writer(Vec::new());
        writer
            .write_record([
                "plain",
                "with,comma",
                "with \"quote\"",
                "with\nline break",
                "",
            ])
            .expect("write record");
        let written = writer.into_inner().expect("flush");
        assert_eq!(
            written,
            b"plain,\"with,comma\",\"with \"\"quote\"\"\",\"with\nline break\",\r\n"
        );
    }

    #[test]
    fn absent_export_block_decodes_to_all_disabled() {
        let cfg = ExportConfig::default();
        for exporter in ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register")
            .iter()
        {
            assert!(
                !exporter.enabled(&cfg),
                "{} should be disabled by default",
                exporter.name()
            );
        }
    }

    #[test]
    fn disabled_config_runs_no_exporters() {
        let summary = aiperf_core::model::metrics::AccumulatorSummary::new();
        let report = NativeReport::new(&summary, None);
        let dir = std::env::temp_dir();
        assert_eq!(
            ExporterRegistry::with_builtin_exporters()
                .expect("built-in exporters register")
                .run(&report, &dir, &ExportConfig::default()),
            0
        );
    }

    /// The emit order is byte-for-byte load-bearing: every local-file writer must
    /// run before every network uploader so an uploaded bundle observes the
    /// on-disk files.
    #[test]
    fn builtin_exporter_emit_order_is_preserved() {
        let names: Vec<&str> = ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register")
            .iter()
            .map(Exporter::name)
            .collect();

        let file_writers = [
            "genai_perf_v1",
            "server_metrics",
            "timeslice",
            "accuracy_csv",
            "accuracy_jsonl",
            "server_metrics_parquet",
            "console_txt",
        ];
        let uploaders = ["mlflow", "wandb"];
        let expected: Vec<&str> = file_writers
            .iter()
            .chain(uploaders.iter().filter(|name| match **name {
                "mlflow" => cfg!(feature = "mlflow"),
                _ => cfg!(feature = "wandb"),
            }))
            .copied()
            .collect();
        assert_eq!(names, expected, "canonical exporter emit order drifted");

        let first_uploader = uploaders
            .iter()
            .filter_map(|name| names.iter().position(|n| n == name))
            .min();
        for writer in &file_writers {
            let writer_position = names.iter().position(|name| name == writer);
            assert!(
                writer_position.is_none() || writer_position < first_uploader.or(Some(usize::MAX)),
                "a network uploader was ordered before local-file writer `{writer}`"
            );
        }
    }

    /// The basic band reaches the registry with no plugin host loaded: without
    /// it a stock run emits no console summary and no `*_aiperf.json`.
    #[test]
    fn builtin_registry_includes_the_basic_band() {
        let registry =
            ExporterRegistry::with_builtin_exporters().expect("built-in exporters register");
        let names: Vec<&str> = registry.names().collect();
        for expected in [
            "genai_perf_v1",
            "server_metrics",
            "timeslice",
            "accuracy_csv",
            "accuracy_jsonl",
            "console_txt",
        ] {
            assert!(
                names.contains(&expected),
                "`{expected}` must be registered without a plugin host; got {names:?}"
            );
        }
    }

    /// Each deferred uploader registers exactly when its own feature is on.
    #[test]
    fn uploader_registration_follows_its_feature() {
        let names: Vec<String> = ExporterRegistry::with_builtin_exporters()
            .expect("built-in exporters register")
            .names()
            .map(str::to_owned)
            .collect();
        assert_eq!(
            names.iter().any(|n| n == "mlflow"),
            cfg!(feature = "mlflow")
        );
        // OTLP is not a post-report sink: the `otel` feature contributes the
        // live `OtelLiveServiceFactory` capability to the application registry
        // instead, and no post-report OTLP exporter exists to register.
        assert!(!names.iter().any(|n| n == "otel"));
        assert_eq!(names.iter().any(|n| n == "wandb"), cfg!(feature = "wandb"));
    }

    #[test]
    fn duplicate_exporter_name_is_rejected() {
        let mut registry = ExporterRegistry::new();
        registry
            .register(0, Arc::new(genai_perf::GenaiPerfV1Exporter))
            .unwrap();
        let error = registry
            .register(5, Arc::new(genai_perf::GenaiPerfV1Exporter))
            .unwrap_err();
        assert_eq!(error, DuplicateName("genai_perf_v1".to_owned()));
    }

    #[test]
    fn declarative_exporter_catalog_preserves_ids_orders_and_feature_gates() {
        let mut catalog = crate::report::model::exporter::EXPORTER_REGISTRATIONS
            .iter()
            .map(|declaration| (declaration.id, declaration.emit_order))
            .collect::<Vec<_>>();
        catalog.sort_unstable_by_key(|(id, order)| (*order, *id));

        let registry =
            ExporterRegistry::with_builtin_exporters().expect("built-in exporters register");
        let actual = registry.iter().map(Exporter::name).collect::<Vec<_>>();
        let expected = catalog.iter().map(|(id, _)| *id).collect::<Vec<_>>();
        assert_eq!(
            actual, expected,
            "registration must preserve declared emit order"
        );
    }

    struct NamedExporter(&'static str);

    impl Exporter for NamedExporter {
        fn name(&self) -> &'static str {
            self.0
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            false
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            Ok(())
        }
    }

    struct FailingPolicyExporter {
        name: &'static str,
        policy: ExporterFailurePolicy,
    }

    impl Exporter for FailingPolicyExporter {
        fn name(&self) -> &'static str {
            self.name
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            anyhow::bail!("deliberate failure")
        }

        fn failure_policy(&self) -> ExporterFailurePolicy {
            self.policy
        }
    }

    #[test]
    fn primary_failure_classification_excludes_advisory_sinks() {
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(FailingPolicyExporter {
                    name: "primary",
                    policy: ExporterFailurePolicy::PrimaryLocal,
                }),
            )
            .unwrap();
        registry
            .register(
                1,
                Arc::new(FailingPolicyExporter {
                    name: "advisory",
                    policy: ExporterFailurePolicy::Advisory,
                }),
            )
            .unwrap();
        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );
        assert_eq!(
            registry.failed_primary_exporters(&outcomes),
            vec!["primary".to_owned()]
        );
    }

    #[test]
    fn canonical_registration_id_drives_outcome_and_marker_failure_id() {
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(FailingPolicyExporter {
                    name: " Foo-Bar ",
                    policy: ExporterFailurePolicy::PrimaryLocal,
                }),
            )
            .unwrap();
        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(outcomes[0].descriptor_id, " Foo-Bar ");
        assert_eq!(
            outcomes[0].registration_id,
            RegistryId::new(" foo_bar ").expect("canonical exporter ID")
        );
        assert_eq!(
            registry.failed_primary_exporters(&outcomes),
            vec![" foo_bar ".to_owned()],
            "marker input must use the normalized registry ID (padding is preserved), \
             not the display spelling"
        );
    }

    #[derive(Clone, Copy)]
    enum PanicStage {
        Enabled,
        Export,
        Announce,
    }

    struct PanicExporter {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        stage: Option<PanicStage>,
    }

    impl Exporter for PanicExporter {
        fn name(&self) -> &'static str {
            if self.stage.is_some() {
                "panic"
            } else {
                "sibling"
            }
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            if matches!(self.stage, Some(PanicStage::Enabled)) {
                panic!("deliberate enabled panic");
            }
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if matches!(self.stage, Some(PanicStage::Export)) {
                panic!("deliberate export panic");
            }
            Ok(())
        }

        fn announced_files(
            &self,
            _report: &dyn ReportView,
            _cfg: &ExportConfig,
        ) -> Vec<FileExport> {
            if matches!(self.stage, Some(PanicStage::Announce)) {
                panic!("deliberate announce panic");
            }
            Vec::new()
        }
    }

    #[test]
    fn exporter_panic_isolated_from_siblings() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(PanicExporter {
                    calls: Arc::clone(&calls),
                    stage: Some(PanicStage::Export),
                }),
            )
            .unwrap();
        registry
            .register(
                1,
                Arc::new(PanicExporter {
                    calls: Arc::clone(&calls),
                    stage: None,
                }),
            )
            .unwrap();
        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(outcomes.len(), 2);
        assert!(!outcomes[0].success);
        assert!(
            outcomes[0]
                .error_message
                .as_deref()
                .is_some_and(|message| message.contains("exporter panicked"))
        );
        assert!(outcomes[1].success);
    }

    fn assert_callback_panic_isolated(stage: PanicStage) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(PanicExporter {
                    calls: Arc::clone(&calls),
                    stage: Some(stage),
                }),
            )
            .unwrap();
        registry
            .register(
                1,
                Arc::new(PanicExporter {
                    calls: Arc::clone(&calls),
                    stage: None,
                }),
            )
            .unwrap();
        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );
        let expected_calls = if matches!(stage, PanicStage::Enabled | PanicStage::Announce) {
            1
        } else {
            2
        };
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::SeqCst),
            expected_calls
        );
        assert_eq!(outcomes.len(), 2);
        assert!(!outcomes[0].success);
        assert!(
            outcomes[0]
                .error_message
                .as_deref()
                .is_some_and(|message| message.contains("exporter panicked"))
        );
        assert!(outcomes[1].success);
    }

    #[test]
    fn enabled_callback_panic_isolated_from_siblings() {
        assert_callback_panic_isolated(PanicStage::Enabled);
    }

    #[test]
    fn announce_callback_panic_isolated_from_siblings() {
        assert_callback_panic_isolated(PanicStage::Announce);
    }

    struct AnnouncingExporter {
        name: &'static str,
        fails: bool,
    }

    impl Exporter for AnnouncingExporter {
        fn name(&self) -> &'static str {
            self.name
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            if self.fails {
                anyhow::bail!("deliberate failure");
            }
            Ok(())
        }

        fn announced_files(
            &self,
            _report: &dyn ReportView,
            _cfg: &ExportConfig,
        ) -> Vec<FileExport> {
            vec![FileExport::new(FileExportOrder::SummaryCsv, self.name)]
        }
    }

    /// The oracle announces every enabled data exporter whatever its export
    /// did, so a failed export keeps its announcement.
    #[test]
    fn announcements_survive_export_failure() {
        let mut registry = ExporterRegistry::new();
        for (order, (name, fails)) in [("ok.csv", false), ("failed.csv", true)]
            .into_iter()
            .enumerate()
        {
            registry
                .register(
                    u32::try_from(order).unwrap(),
                    Arc::new(AnnouncingExporter { name, fails }),
                )
                .unwrap();
        }
        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );
        assert_eq!(outcomes.len(), 2);
        assert!(outcomes[0].success);
        assert!(!outcomes[1].success);
        for (outcome, name) in outcomes.iter().zip(["ok.csv", "failed.csv"]) {
            assert_eq!(
                outcome.file_exports,
                vec![FileExport::new(FileExportOrder::SummaryCsv, name)]
            );
        }
    }

    struct PanickingNameExporter {
        name_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Exporter for PanickingNameExporter {
        fn name(&self) -> &'static str {
            if self
                .name_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                == 0
            {
                "name_panic"
            } else {
                panic!("deliberate name panic");
            }
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn transient_name_callback_is_captured_once_and_outcome_stable() {
        let name_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(PanickingNameExporter {
                    name_calls: Arc::clone(&name_calls),
                }),
            )
            .unwrap();
        registry
            .register(
                1,
                Arc::new(PanicExporter {
                    calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    stage: None,
                }),
            )
            .unwrap();

        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(
            name_calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "name is captured exactly once during registration"
        );
        assert_eq!(outcomes[0].descriptor_id, "name_panic");
        assert!(outcomes[0].success);
        assert!(outcomes[1].success);
        assert!(registry.failed_primary_exporters(&outcomes).is_empty());
    }

    struct RegistrationNamePanicExporter {
        name_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Exporter for RegistrationNamePanicExporter {
        fn name(&self) -> &'static str {
            self.name_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            panic!("deliberate registration name panic");
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn registration_name_panic_uses_stored_fallback_and_classifies_failure() {
        let name_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(RegistrationNamePanicExporter {
                    name_calls: Arc::clone(&name_calls),
                }),
            )
            .unwrap();

        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(
            name_calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "a registration panic must not trigger a second name callback"
        );
        assert_eq!(outcomes[0].descriptor_id, "exporter_0");
        assert!(!outcomes[0].success);
        assert_eq!(
            registry.failed_primary_exporters(&outcomes),
            vec!["exporter_0".to_owned()]
        );
    }

    struct SuccessfulNamedExporter(&'static str);

    impl Exporter for SuccessfulNamedExporter {
        fn name(&self) -> &'static str {
            self.0
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn empty_exporter_name_uses_fallback_id_and_classifies_failure() {
        let mut registry = ExporterRegistry::new();
        registry
            .register(0, Arc::new(SuccessfulNamedExporter("sibling")))
            .unwrap();
        registry
            .register(10, Arc::new(SuccessfulNamedExporter("")))
            .unwrap();

        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(
            outcomes
                .iter()
                .map(|outcome| outcome.descriptor_id.as_str())
                .collect::<Vec<_>>(),
            vec!["sibling", "exporter_1"]
        );
        assert!(outcomes[0].success);
        assert!(!outcomes[1].success);
        assert!(
            outcomes[1]
                .error_message
                .as_deref()
                .is_some_and(|message| message.contains("exporter reported an invalid name")),
            "{:?}",
            outcomes[1].error_message
        );
        assert_eq!(
            registry.failed_primary_exporters(&outcomes),
            vec!["exporter_1".to_owned()]
        );
    }

    #[test]
    fn name_callback_panic_identity_does_not_drift_when_emit_order_is_reversed() {
        let name_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                20,
                Arc::new(PanickingNameExporter {
                    name_calls: Arc::clone(&name_calls),
                }),
            )
            .unwrap();
        registry
            .register(0, Arc::new(SuccessfulNamedExporter("sibling")))
            .unwrap();

        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(
            outcomes
                .iter()
                .map(|outcome| outcome.descriptor_id.as_str())
                .collect::<Vec<_>>(),
            vec!["sibling", "name_panic"]
        );
        assert!(outcomes[0].success);
        assert!(outcomes[1].success);
        assert!(registry.failed_primary_exporters(&outcomes).is_empty());
    }

    #[test]
    fn name_callback_panic_does_not_collide_with_real_exporter_index_id() {
        let name_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(PanickingNameExporter {
                    name_calls: Arc::clone(&name_calls),
                }),
            )
            .unwrap();
        registry
            .register(20, Arc::new(SuccessfulNamedExporter("exporter_0")))
            .unwrap();

        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(
            outcomes
                .iter()
                .map(|outcome| outcome.descriptor_id.as_str())
                .collect::<Vec<_>>(),
            vec!["name_panic", "exporter_0"]
        );
        assert!(outcomes[0].success);
        assert!(outcomes[1].success);
        assert!(registry.failed_primary_exporters(&outcomes).is_empty());
    }

    struct PanickingFailurePolicyExporter {
        name_calls: Arc<std::sync::atomic::AtomicUsize>,
        policy_calls: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Exporter for PanickingFailurePolicyExporter {
        fn name(&self) -> &'static str {
            self.name_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            "policy_panic"
        }

        fn enabled(&self, _cfg: &ExportConfig) -> bool {
            true
        }

        fn export(
            &self,
            _report: &dyn ReportView,
            _artifact_dir: &Path,
            _cfg: &ExportConfig,
        ) -> anyhow::Result<()> {
            Ok(())
        }

        fn failure_policy(&self) -> ExporterFailurePolicy {
            self.policy_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            panic!("deliberate failure-policy panic");
        }
    }

    #[test]
    fn failure_policy_callback_panic_uses_primary_fallback_and_classifies_once() {
        let name_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let policy_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut registry = ExporterRegistry::new();
        registry
            .register(
                0,
                Arc::new(PanickingFailurePolicyExporter {
                    name_calls: Arc::clone(&name_calls),
                    policy_calls: Arc::clone(&policy_calls),
                }),
            )
            .unwrap();
        registry
            .register(
                1,
                Arc::new(PanicExporter {
                    calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                    stage: None,
                }),
            )
            .unwrap();

        let report = aiperf_core::model::metrics::NativeReport::new(
            &aiperf_core::model::metrics::AccumulatorSummary::new(),
            None,
        );
        let outcomes = registry.run_collect(
            &report,
            tempfile::tempdir().unwrap().path(),
            &ExportConfig::default(),
        );

        assert_eq!(
            name_calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "name is captured exactly once during registration"
        );
        assert_eq!(
            policy_calls.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "failure policy is not re-read during terminal classification"
        );
        assert_eq!(outcomes[0].descriptor_id, "policy_panic");
        assert!(!outcomes[0].success);
        assert!(outcomes[1].success);
        assert_eq!(
            registry.failed_primary_exporters(&outcomes),
            vec!["policy_panic".to_owned()]
        );
    }

    struct Selected;
    struct Unselected;

    fn selected_bundle() -> std::any::TypeId {
        std::any::TypeId::of::<Selected>()
    }

    fn unselected_bundle() -> std::any::TypeId {
        std::any::TypeId::of::<Unselected>()
    }

    fn register_alpha(
        registry: &mut dyn crate::report::model::exporter::ExporterRegistrySink,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError> {
        registry.register_declared_exporter("alpha", 10, Arc::new(NamedExporter("alpha")))
    }

    fn register_zulu(
        registry: &mut dyn crate::report::model::exporter::ExporterRegistrySink,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError> {
        registry.register_declared_exporter("zulu", 10, Arc::new(NamedExporter("zulu")))
    }

    fn register_conflicting_alpha(
        registry: &mut dyn crate::report::model::exporter::ExporterRegistrySink,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError> {
        registry.register_declared_exporter("alpha", 11, Arc::new(NamedExporter("alpha")))
    }

    fn fail_registration(
        _registry: &mut dyn crate::report::model::exporter::ExporterRegistrySink,
    ) -> Result<(), crate::report::model::exporter::ExporterRegistrationError> {
        Err(
            crate::report::model::exporter::ExporterRegistrationError::Validation(
                "exporter constructor failed".into(),
            ),
        )
    }

    fn declaration(
        id: &'static str,
        emit_order: u32,
        register: fn(
            &mut dyn crate::report::model::exporter::ExporterRegistrySink,
        )
            -> Result<(), crate::report::model::exporter::ExporterRegistrationError>,
    ) -> crate::report::model::exporter::ExporterRegistration {
        crate::report::model::exporter::ExporterRegistration {
            bundle_type_id: selected_bundle,
            origin: crate::report::model::exporter::DeclarationOrigin {
                module: "export::tests",
                implementation: id,
            },
            id,
            emit_order,
            register,
        }
    }

    #[test]
    fn declarative_exporter_application_is_transactional_and_tie_breaks_by_id() {
        let mut registry = ExporterRegistry::new();
        registry
            .register(0, Arc::new(NamedExporter("manual")))
            .unwrap();
        let duplicates = [
            declaration("alpha-exporter", 1, register_alpha),
            declaration("alpha_exporter", 2, register_zulu),
        ];
        let error = crate::report::model::exporter::apply_exporter_declarations(
            &mut registry,
            std::any::TypeId::of::<Selected>(),
            &duplicates,
        )
        .unwrap_err();
        assert!(error.to_string().contains("duplicate exporter declaration"));
        assert_eq!(registry.names().collect::<Vec<_>>(), ["manual"]);

        let mut registry = ExporterRegistry::new();
        let declarations = [
            declaration("zulu", 10, register_zulu),
            crate::report::model::exporter::ExporterRegistration {
                bundle_type_id: unselected_bundle,
                origin: crate::report::model::exporter::DeclarationOrigin {
                    module: "export::tests",
                    implementation: "unselected",
                },
                id: "unselected",
                emit_order: 0,
                register: register_alpha,
            },
            declaration("alpha", 10, register_alpha),
            declaration("failure", 20, fail_registration),
        ];
        let error = crate::report::model::exporter::apply_exporter_declarations(
            &mut registry,
            std::any::TypeId::of::<Selected>(),
            &declarations,
        )
        .unwrap_err();
        assert!(error.to_string().contains("exporter constructor failed"));
        assert_eq!(registry.names().collect::<Vec<_>>(), Vec::<&str>::new());

        crate::report::model::exporter::apply_exporter_declarations(
            &mut registry,
            std::any::TypeId::of::<Selected>(),
            &declarations[..3],
        )
        .unwrap();
        assert_eq!(
            registry.iter().map(Exporter::name).collect::<Vec<_>>(),
            ["alpha", "zulu"]
        );

        let conflicting = [declaration("alpha", 11, register_conflicting_alpha)];
        assert!(
            crate::report::model::exporter::apply_exporter_declarations(
                &mut registry,
                std::any::TypeId::of::<Selected>(),
                &conflicting,
            )
            .is_err()
        );
        assert_eq!(
            registry.iter().map(Exporter::name).collect::<Vec<_>>(),
            ["alpha", "zulu"]
        );
    }
}
