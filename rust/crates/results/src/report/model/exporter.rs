// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `Exporter` trait and `ExporterOutcome` shared by all exporter plugins.
//!
//! The trait takes `&dyn ReportView` and `&ExportConfig` (both from this crate)
//! so plugin crates can implement it without depending on
//! `aiperf-engine`.  Both sides of the dlopen boundary link the same shared
//! allocator, so `Arc<dyn Exporter + Send + Sync>` transfers safely.

use std::any::TypeId;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use linkme::distributed_slice;

use aiperf_core::registry::registry_id::{DuplicateName, RegistryId};

use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::report_view::ReportView;

/// Whether an exporter failure invalidates the requested local result set.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExporterFailurePolicy {
    /// A requested local artifact is load-bearing for the run result.
    PrimaryLocal,
    /// The exporter is supplemental (for example, an external upload).
    Advisory,
}

/// One output format or destination for the finalized native-v2 report.
///
/// Object-safe (`&dyn Exporter`) so the registry is a heterogeneous static
/// list.  The call site is synchronous with no ambient Tokio runtime (the
/// execution runtime is already torn down by the time the report is
/// committed), so a sink needing async network I/O drives its own short-lived
/// `current_thread` runtime internally.
pub trait Exporter {
    /// Stable identifier for logs and error context.
    fn name(&self) -> &'static str;

    /// Whether this sink runs for the given export policy.
    fn enabled(&self, cfg: &ExportConfig) -> bool;

    /// Emit the report to this sink's format/destination.  `artifact_dir` is
    /// the run's exclusive, already-created artifact target; file sinks join
    /// their output name onto it.
    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()>;

    /// Files this sink announces in the end-of-run console summary — the
    /// oracle's `get_export_info` (`CSV Export: <path>`).
    ///
    /// Evaluated for every enabled sink whatever [`Exporter::export`] did,
    /// because the oracle lists each data exporter that its configuration
    /// and data availability enable (`DataExporterDisabled` is the only
    /// gate), not each file that was written. A sink whose write gate is the
    /// oracle's availability gate shares one predicate between the two
    /// methods. Defaulted to empty: sinks with no oracle data exporter
    /// announce nothing.
    fn announced_files(&self, _report: &dyn ReportView, _cfg: &ExportConfig) -> Vec<FileExport> {
        Vec::new()
    }

    /// Classify an export failure for the run terminal status.
    ///
    /// Local result sinks are primary by default. External destinations should
    /// override this to [`ExporterFailurePolicy::Advisory`] so an unavailable
    /// remote service does not invalidate the committed local report.
    fn failure_policy(&self) -> ExporterFailurePolicy {
        ExporterFailurePolicy::PrimaryLocal
    }
}

/// One user-facing file announced in the end-of-run console summary.
///
/// Like the oracle, an announcement names the configured path of an enabled
/// exporter; it does not prove the file was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileExport {
    /// Summary position and label; the oracle lists data exporters in plugin
    /// order.
    pub order: FileExportOrder,
    /// File name relative to the run's artifact directory, or
    /// [`FileExport::ARTIFACT_DIRECTORY`] when the announcement names the
    /// artifact directory itself.
    pub file_name: String,
}

impl FileExport {
    /// `file_name` spelling for an announcement of the artifact directory
    /// itself (the oracle's W&B line prints the directory it uploaded).
    pub const ARTIFACT_DIRECTORY: &'static str = ".";

    /// Announce `file_name` under `order`'s oracle label.
    #[must_use]
    pub fn new(order: FileExportOrder, file_name: impl Into<String>) -> Self {
        Self {
            order,
            file_name: file_name.into(),
        }
    }

    /// Oracle `FileExportInfo.export_type` label, verbatim.
    #[must_use]
    pub fn label(&self) -> &'static str {
        self.order.label()
    }

    /// Raw request/response records (`profile_export_raw.jsonl`), which the
    /// record lane writes outside the exporter plane.
    #[must_use]
    pub fn raw_records(file_name: impl Into<String>) -> Self {
        Self::new(FileExportOrder::RawRecords, file_name)
    }

    /// Per-request outputs (`outputs.json`), which the record lane writes
    /// outside the exporter plane.
    #[must_use]
    pub fn outputs_json(file_name: impl Into<String>) -> Self {
        Self::new(FileExportOrder::OutputsJson, file_name)
    }
}

/// Oracle data-exporter plugin order (`plugins.yaml` `data_exporter`), which
/// fixes the order of the end-of-run export lines regardless of native
/// emit order.
///
/// `server_metrics_parquet` has no variant: the oracle's
/// `get_exported_file_infos` skips it, so the parquet file is never announced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FileExportOrder {
    /// `profile_export_aiperf.csv`.
    SummaryCsv,
    /// `profile_export_aiperf.json`.
    SummaryJson,
    /// MLflow export metadata (`mlflow_export.json`).
    Mlflow,
    /// Weights & Biases upload of the artifact directory.
    Wandb,
    /// Raw request/response records.
    RawRecords,
    /// Server-metrics CSV.
    ServerMetricsCsv,
    /// Server-metrics JSON.
    ServerMetricsJson,
    /// Timeslice CSV.
    TimesliceCsv,
    /// Timeslice JSON.
    TimesliceJson,
    /// Accuracy results CSV.
    AccuracyCsv,
    /// Per-request outputs JSON.
    OutputsJson,
}

impl FileExportOrder {
    /// The oracle exporter's `get_export_info().export_type`, verbatim.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SummaryCsv => "CSV Export",
            Self::SummaryJson => "JSON Export",
            Self::Mlflow => "MLflow Tracking Export Metadata",
            Self::Wandb => "Weights & Biases Run Upload",
            Self::RawRecords => "Raw Records",
            Self::ServerMetricsCsv => "Server Metrics CSV Export",
            Self::ServerMetricsJson => "Server Metrics JSON Export",
            Self::TimesliceCsv => "Timeslice CSV Export",
            Self::TimesliceJson => "Timeslice JSON Export",
            Self::AccuracyCsv => "accuracy_csv",
            Self::OutputsJson => "Outputs JSON",
        }
    }
}

/// Destination for a typed exporter declaration.
///
/// The application-owned registry implements this boundary without forcing
/// independently packaged exporters to depend on that application crate.
pub trait ExporterRegistrySink {
    /// Register an exporter whose declarative identity and constructed identity
    /// must agree.
    fn register_declared_exporter(
        &mut self,
        declared_id: &str,
        emit_order: u32,
        exporter: Arc<dyn Exporter + Send + Sync>,
    ) -> Result<(), ExporterRegistrationError>;
}

/// Stable source location for one declarative exporter registration.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct DeclarationOrigin {
    /// Module containing the declaration.
    pub module: &'static str,
    /// Concrete exporter type named by the declaration.
    pub implementation: &'static str,
}

/// One link-time exporter declaration.
pub struct ExporterRegistration {
    /// Private package-bundle marker selected by the application.
    pub bundle_type_id: fn() -> TypeId,
    /// Declaration source used for deterministic ordering and diagnostics.
    pub origin: DeclarationOrigin,
    /// Stable declared exporter name.
    pub id: &'static str,
    /// Observable exporter emission priority.
    pub emit_order: u32,
    /// Construct and register the exporter.
    pub register: fn(&mut dyn ExporterRegistrySink) -> Result<(), ExporterRegistrationError>,
}

/// Static exporter declarations linked into this executable.
#[distributed_slice]
pub static EXPORTER_REGISTRATIONS: [ExporterRegistration];

/// Register one [`ExporterRegistration`] literal into [`EXPORTER_REGISTRATIONS`].
///
/// The registering crate depends on `aiperf-core` and `linkme` directly.
#[macro_export]
macro_rules! register_exporter {
    ($value:expr $(,)?) => {
        ::aiperf_core::register! {
            slice: $crate::report::model::exporter::EXPORTER_REGISTRATIONS,
            ty: $crate::report::model::exporter::ExporterRegistration,
            value: $value
        }
    };
}

/// Failure while validating or applying declarative exporter registrations.
#[derive(Debug, thiserror::Error)]
pub enum ExporterRegistrationError {
    /// A declaration supplied an invalid static identifier.
    #[error("exporter declaration at {module} for {implementation} has an empty ID")]
    EmptyDeclarationId {
        /// Module containing the declaration.
        module: &'static str,
        /// Concrete exporter type named by the declaration.
        implementation: &'static str,
    },
    /// Multiple declarations normalized to one identifier.
    #[error(
        "duplicate exporter declaration {id:?}: {first_module} ({first_implementation}) and {second_module} ({second_implementation})"
    )]
    DuplicateDeclaration {
        /// Normalized conflicting identity.
        id: RegistryId,
        /// Module of the first declaration.
        first_module: &'static str,
        /// Implementation of the first declaration.
        first_implementation: &'static str,
        /// Module of the second declaration.
        second_module: &'static str,
        /// Implementation of the second declaration.
        second_implementation: &'static str,
    },
    /// A constructed exporter reported a different identity than its declaration.
    #[error("declared exporter ID {declared:?} does not match constructed exporter ID {actual:?}")]
    IdentityMismatch {
        /// Normalized declaration identity.
        declared: RegistryId,
        /// Normalized exporter identity.
        actual: RegistryId,
    },
    /// A dynamically constructed exporter supplied an invalid identity.
    #[error("invalid constructed exporter ID {0:?}")]
    InvalidConstructedId(String),
    /// The application registry already contains this exporter identity.
    #[error(transparent)]
    DuplicateName(#[from] DuplicateName),
    /// A declaration constructor failed before registration.
    #[error("{0}")]
    Validation(String),
}

/// Apply declarations selected by one explicit package bundle.
pub fn apply_exporter_bundle<M: 'static, R: ExporterRegistrySink + Clone>(
    registry: &mut R,
) -> Result<(), ExporterRegistrationError> {
    apply_exporter_declarations(registry, TypeId::of::<M>(), &EXPORTER_REGISTRATIONS)
}

/// Apply an injected declaration table selected by one bundle marker.
///
/// This is public so category owners can test declaration tables without
/// contaminating the process-global distributed slice.
pub fn apply_exporter_declarations<R: ExporterRegistrySink + Clone>(
    registry: &mut R,
    bundle_type_id: TypeId,
    registrations: &[ExporterRegistration],
) -> Result<(), ExporterRegistrationError> {
    let mut declarations = registrations
        .iter()
        .filter(|declaration| (declaration.bundle_type_id)() == bundle_type_id)
        .collect::<Vec<_>>();
    declarations.sort_by_key(|declaration| {
        (
            declaration.emit_order,
            declaration_id(declaration.id),
            declaration.origin,
        )
    });
    validate_declarations(&declarations)?;

    let mut staged = registry.clone();
    for declaration in declarations {
        (declaration.register)(&mut staged)?;
    }
    *registry = staged;
    Ok(())
}

fn declaration_id(id: &str) -> String {
    aiperf_core::registry::registry_id::normalize_ident(id)
}

fn validate_declarations(
    declarations: &[&ExporterRegistration],
) -> Result<(), ExporterRegistrationError> {
    let mut names = BTreeMap::new();
    for declaration in declarations {
        let id = RegistryId::new(declaration.id).map_err(|_| {
            ExporterRegistrationError::EmptyDeclarationId {
                module: declaration.origin.module,
                implementation: declaration.origin.implementation,
            }
        })?;
        if let Some(existing) = names.insert(id.clone(), declaration.origin) {
            return Err(ExporterRegistrationError::DuplicateDeclaration {
                id,
                first_module: existing.module,
                first_implementation: existing.implementation,
                second_module: declaration.origin.module,
                second_implementation: declaration.origin.implementation,
            });
        }
    }
    Ok(())
}

/// The structured result of running one exporter descriptor.
#[derive(Debug, Clone)]
pub struct ExporterOutcome {
    /// Canonical registry identifier captured during exporter registration.
    ///
    /// This is the machine-facing identity used for terminal classification,
    /// readiness markers, and diagnostics. It is distinct from
    /// [`Self::descriptor_id`], which retains the callback's display spelling.
    pub registration_id: RegistryId,
    /// The exporter's registry identifier.
    ///
    /// This preserves the callback's display spelling for human-facing
    /// diagnostics. Machine-facing paths must use [`Self::registration_id`].
    pub descriptor_id: String,
    /// The failure policy captured for this descriptor before callbacks run.
    ///
    /// Keeping this snapshot on the outcome lets terminal classification use
    /// the same policy that was observed during the isolated exporter pass
    /// without invoking a plugin callback a second time.
    pub failure_policy: ExporterFailurePolicy,
    /// Whether [`Exporter::export`] returned `Ok`.
    pub success: bool,
    /// The chained error detail when `success` is false, otherwise `None`.
    pub error_message: Option<String>,
    /// [`Exporter::announced_files`] of an enabled sink, kept whether or not
    /// the export succeeded; empty when a callback panicked before
    /// announcing.
    pub file_exports: Vec<FileExport>,
}
