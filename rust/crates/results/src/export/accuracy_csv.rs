// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Accuracy CSV sink for `accuracy_results.csv`.
//!
//! The header region opens with `# grader_engine: <engine>` comment rows
//! (a named contract change: the oracle's five-column
//! contract is preserved exactly below them, and readers honoring the `#`
//! comment convention skip the label): one engine row for `python`, and for
//! `native` a second row carrying the fixed not-comparable-with-Python-AIPerf disclosure.
//! The header is `task,correct,total,unparsed,accuracy`. An `OVERALL` row
//! precedes task rows in alphabetical task-id order:
//! - `task` — `"OVERALL"` for the overall rollup, else the task id.
//! - `correct`, `total`, and `unparsed` are integer rollup counts.
//! - `accuracy` is the correct/total ratio to four decimals, or empty when the
//!   rate is absent. A zero-filled registered task (loaded but never
//!   dispatched) therefore writes a blank cell rather than a misleading
//!   `0.0000`. A present non-finite rate also renders blank as a deliberate
//!   accepted-different policy, not
//!   because its `f64` kind is unavailable.
//!
//! `OVERALL` is retained whenever per-task rows exist, including when its own
//! population and rate are zero/absent. A file is still written when only
//! zero-filled registered task rows exist. No file is written without accuracy
//! analysis, or when neither an overall population nor any per-task row exists.

use std::path::Path;

use crate::export::{ExportConfig, Exporter, crlf_csv_writer};
use crate::report::model::exporter::FileExport;
use crate::report::model::exporter::FileExportOrder;
use aiperf_core::model::report::accuracy_output::AccuracyRollup;
use aiperf_core::model::report::export_sdk::helpers::format_csv_float_with_precision;
use aiperf_core::model::report::report_view::ReportView;

/// Fixed output file name, joined onto the run's artifact directory. A constant
/// literal, so no path-traversal component can enter the join.
const ACCURACY_CSV_FILE: &str = "accuracy_results.csv";

/// The accuracy CSV [`Exporter`].
pub struct AccuracyCsvExporter;

impl Exporter for AccuracyCsvExporter {
    fn name(&self) -> &'static str {
        "accuracy_csv"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.accuracy_csv.enabled
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        _cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let Some(analysis) = report.accuracy() else {
            // No analysis produces no artifact.
            return Ok(());
        };
        let summary = &analysis.summary;
        if summary.overall.n == 0 && summary.per_task.is_empty() {
            // No overall metric and no registered task metrics: the oracle has
            // nothing to export and writes no file.
            return Ok(());
        }

        std::fs::create_dir_all(artifact_dir)?;

        // Header-region engine label (the contract change named above),
        // written as raw bytes: the csv crate enforces a consistent record
        // width, and the one-field comment rows must not weaken the
        // five-field contract region's own width checking. Both values are
        // compile-time-closed (the engine name comes from the closed
        // `GraderEngine` set and the disclosure is a fixed constant), so no
        // field content can carry a CR/LF into the comment region.
        let mut bytes: Vec<u8> = Vec::new();
        if let Some(engine) = report.grader_engine() {
            bytes.extend_from_slice(format!("# grader_engine: {}\r\n", engine.engine).as_bytes());
            if let Some(native) = &engine.native {
                bytes.extend_from_slice(format!("# {}\r\n", native.disclosure).as_bytes());
            }
        }

        let mut writer = crlf_csv_writer(bytes);
        writer.write_record(["task", "correct", "total", "unparsed", "accuracy"])?;
        // Keep the overall row whenever task rows exist, even when every row is
        // zero-filled and the overall rate is absent.
        write_row(&mut writer, "OVERALL", &summary.overall)?;
        for (task, rollup) in &summary.per_task {
            write_row(&mut writer, task.as_str(), rollup)?;
        }
        let bytes = writer.into_inner().map_err(|error| error.into_error())?;
        aiperf_core::fsio::atomic_replace::publish(
            artifact_dir,
            ACCURACY_CSV_FILE,
            crate::export::ACCURACY_TEMPORARY_PREFIX,
            |file| std::io::Write::write_all(file, &bytes),
        )?;
        Ok(())
    }

    /// Oracle `AccuracyDataExporter` is disabled only when accuracy mode is
    /// off, so the line prints for every accuracy run — even one where no file
    /// is written (no analysis, or neither an overall row nor any task row).
    fn announced_files(&self, _report: &dyn ReportView, _cfg: &ExportConfig) -> Vec<FileExport> {
        vec![FileExport::new(
            FileExportOrder::AccuracyCsv,
            ACCURACY_CSV_FILE,
        )]
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::BuiltinExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "AccuracyCsvExporter",
    },
    id: "accuracy_csv",
    emit_order: 3,
    register: |registry| {
        registry.register_declared_exporter(
            "accuracy_csv",
            3,
            std::sync::Arc::new(AccuracyCsvExporter),
        )
    },
});

/// Write one CSV data row for a rollup.
fn write_row<W: std::io::Write>(
    writer: &mut csv::Writer<W>,
    task: &str,
    rollup: &AccuracyRollup,
) -> anyhow::Result<()> {
    // Missing accuracy is an empty cell, including the absent rate of a
    // zero-filled task that received no dispatched records; present finite
    // values use four decimals. A present non-finite rate also renders empty
    // as a deliberate accepted-different policy, consistent with the JSON
    // sibling's `null`; `AccuracyRollup` retains its `f64` kind, so this is not
    // the kind-erasing `ReportValue` limitation.
    let accuracy = rollup.accuracy.map_or_else(String::new, |value| {
        if value.is_finite() {
            format_csv_float_with_precision(value, 4)
        } else {
            String::new()
        }
    });
    writer.write_record([
        task,
        &rollup.correct_count.to_string(),
        &rollup.n.to_string(),
        &rollup.unparsed_count.to_string(),
        &accuracy,
    ])?;
    Ok(())
}

#[cfg(test)]
mod tests;
