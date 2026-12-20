// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-of-run console projection and the `profile_export_console.txt` sink.
//!
//! [`console_document`] projects a finalized report into the exact sequence of
//! `Console.print` calls the Python oracle's console exporters make
//! (`ExporterManager._run_console_exporters`, pinned ai-dynamo/aiperf @
//! 62510dc2b): the incomplete-results warning first, then every
//! `console_exporter` plugin in `plugins.yaml` order — API-error insight
//! panels, error summary, experimental / HTTP-trace / internal developer
//! tables, the grouped metrics tables, the Spec Decode table and its
//! accepted-draft histogram line, the GPU vendor disclaimer, the NVIDIA and
//! AMD power-efficiency tables, the SGLang speculative-decoding table, the
//! per-GPU telemetry tables, the usage-discrepancy and OSL-mismatch warning
//! panels, the truncation notice (pinned ai-dynamo/aiperf @ ea6756d1, which is
//! the first pin carrying that plugin; the rest of the order is @ 62510dc2b),
//! and the accuracy table. Markup strings, print keyword arguments,
//! blank-line prints (`console.print("\n")` versus `console.print()`), and
//! table, column, and panel attributes are the oracle's, so the document
//! replays through `aiperf-rich` byte-for-byte as the oracle console would.
//!
//! The artifact is the document rendered on Rich's recording console at
//! `cfg.width` and exported with `export_text(styles=False)` — the same
//! [`PlainTextEncoder`] path a non-styled parent uses, so a piped parent's
//! output equals the artifact bytes. Rendering never probes a terminal.
//!
//! Report-derived strings pass through `escape_data` before entering
//! markup. Deliberate discrepancies from the oracle are noted where they occur.

use std::path::Path;

use crate::rich::align::AlignMethod;
use crate::rich::console::{ConsoleConfig, PlainTextEncoder};
use crate::rich::document::{DocColumn, DocPanel, DocRenderable, DocTable, Document, PrintCall};
use crate::rich::error::RichError;
use crate::rich::markup::{escape, escape_tags};
use crate::rich::text::Justify;
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::model::report::report_output::MetricEntry;
use aiperf_core::model::report::report_output::MetricSeries;
use aiperf_core::model::report::report_output::ReportStats;
use aiperf_core::model::report::report_output::ReportValue;
use aiperf_core::model::report::report_view::ReportView;

use crate::export::{ExportConfig, Exporter};

mod gpu;
mod metrics;
mod server;
mod warnings;

/// Default artifact filename; an authored stem writes `<stem>_console.txt`.
const CONSOLE_TXT_FILENAME: &str = "profile_export_console.txt";

/// The console artifact's file name (`<stem>_console.txt` under a stem).
#[must_use]
pub fn console_txt_file_name(cfg: &ConsoleTxtExportConfig) -> String {
    aiperf_core::model::report::export_config::stemmed_export_name(
        cfg.stem.as_deref(),
        CONSOLE_TXT_FILENAME,
        "_console.txt",
    )
}

/// The fixed-width console-artifact [`Exporter`].
pub struct ConsoleTxtExporter;

impl Exporter for ConsoleTxtExporter {
    fn name(&self) -> &'static str {
        "console_txt"
    }

    fn enabled(&self, cfg: &ExportConfig) -> bool {
        cfg.console_txt.enabled
    }

    fn export(
        &self,
        report: &dyn ReportView,
        artifact_dir: &Path,
        cfg: &ExportConfig,
    ) -> anyhow::Result<()> {
        let text = render_console_txt(report, &cfg.console_txt, cfg.visibility)
            .map_err(|error| anyhow::anyhow!("render console summary: {error}"))?;
        let name = console_txt_file_name(&cfg.console_txt);
        let path =
            aiperf_core::model::report::export_config::export_artifact_path(artifact_dir, &name)?;
        std::fs::write(&path, text)
            .map_err(|error| anyhow::anyhow!("write {}: {error}", path.display()))?;
        Ok(())
    }
}

crate::register_exporter!(crate::report::model::exporter::ExporterRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::export::BuiltinExportersMarker>(),
    origin: crate::report::model::exporter::DeclarationOrigin {
        module: module_path!(),
        implementation: "ConsoleTxtExporter",
    },
    id: "console_txt",
    emit_order: 5,
    register: |registry| {
        registry.register_declared_exporter(
            "console_txt",
            5,
            std::sync::Arc::new(ConsoleTxtExporter),
        )
    },
});

/// Every `Console.print` call the oracle's console exporters make for this
/// report, in order.
#[must_use]
pub fn console_document(
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    visibility: MetricVisibility,
) -> Document {
    let mut document = Document::new();
    let prints = &mut document.prints;
    warnings::incomplete_results(prints, report);
    warnings::api_errors(prints, report);
    warnings::error_summary(prints, report);
    if visibility.allows_experimental() {
        metrics::exporter(
            prints,
            report,
            cfg,
            metrics::MetricTable::Experimental {
                show_internal: visibility.allows_internal(),
            },
        );
    }
    if cfg.trace_timing {
        metrics::exporter(prints, report, cfg, metrics::MetricTable::HttpTrace);
    }
    if visibility.allows_internal() {
        metrics::exporter(
            prints,
            report,
            cfg,
            metrics::MetricTable::Internal {
                show_experimental: visibility.allows_experimental(),
            },
        );
    }
    metrics::exporter(prints, report, cfg, metrics::MetricTable::Public);
    metrics::spec_decode(prints, report, cfg);
    gpu::vendor_disclaimer(prints, report, cfg);
    metrics::exporter(prints, report, cfg, metrics::MetricTable::PowerNvidia);
    metrics::exporter(prints, report, cfg, metrics::MetricTable::PowerAmd);
    server::speculative_decoding(prints, report, cfg);
    gpu::telemetry(prints, report, cfg);
    warnings::usage_discrepancy(prints, report, cfg);
    warnings::osl_mismatch(prints, report, cfg);
    warnings::truncation_notice(prints, report);
    if let Some(analysis) = report.accuracy() {
        prints.extend(crate::export::accuracy_console::accuracy_prints(
            &analysis.summary,
            report.grader_engine(),
        ));
    }
    document
}

/// Render the `profile_export_console.txt` body: the document on Rich's
/// recording console at `cfg.width`, exported as plain text.
pub(crate) fn render_console_txt(
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
    visibility: MetricVisibility,
) -> Result<String, RichError> {
    render_plain(
        &console_document(report, cfg, visibility),
        usize::from(cfg.width),
    )
}

/// Render `document` as `Console(record=True, width=width)` +
/// `export_text(styles=False)` would.
pub(crate) fn render_plain(document: &Document, width: usize) -> Result<String, RichError> {
    document.render_with(
        ConsoleConfig::new(width),
        &PlainTextEncoder,
        0..document.prints.len(),
    )
}

/// `console.print(markup)`.
pub(crate) fn print_markup(markup: impl Into<String>) -> PrintCall {
    PrintCall::new(vec![DocRenderable::markup(markup)])
}

/// `console.print()`: one empty line.
pub(crate) fn print_blank() -> PrintCall {
    PrintCall::new(Vec::new())
}

/// `console.print("\n")`: two empty lines.
pub(crate) fn print_newline() -> PrintCall {
    print_markup("\n")
}

/// `console.print(renderable)`.
pub(crate) fn print_object(object: DocRenderable) -> PrintCall {
    PrintCall::new(vec![object])
}

/// `Table(title=title)` with every other attribute at its default.
pub(crate) fn titled_table(title: impl Into<String>) -> DocTable {
    DocTable {
        title: Some(Box::new(DocRenderable::markup(title))),
        ..DocTable::default()
    }
}

/// `table.add_column(header, justify=justify, style=style)`.
pub(crate) fn column(header: &str, justify: Justify, style: Option<&str>) -> DocColumn {
    let mut column = DocColumn::new(DocRenderable::markup(header));
    column.justify = justify;
    if let Some(style) = style {
        column.style = Some(style.to_string());
    }
    column
}

/// The oracle's warning panel: `Panel(body, title=title,
/// border_style="bold yellow", title_align="center", padding=(0, 2),
/// expand=False)`.
pub(crate) fn warning_panel(title: &str, body: DocRenderable) -> DocPanel {
    let mut panel = DocPanel::new(body);
    panel.title = Some(Box::new(DocRenderable::markup(title)));
    panel.border_style = Some("bold yellow".to_string());
    panel.title_align = AlignMethod::Center;
    panel.padding = [0, 2, 0, 2];
    panel.expand = false;
    panel
}

/// The truncation notice's panel: `Panel(body, title=title,
/// border_style="bold cyan", title_align="center", padding=(0, 2),
/// expand=False)` — the warning panel with a cyan border.
pub(crate) fn notice_panel(title: &str, body: DocRenderable) -> DocPanel {
    let mut panel = warning_panel(title, body);
    panel.border_style = Some("bold cyan".to_string());
    panel
}

/// Escape report data for embedding in markup where no tag immediately
/// follows it. A trailing `\\` stays single, as the oracle prints it.
pub(crate) fn escape_data(text: &str) -> String {
    escape_tags(text)
}

/// Escape report data that a tag immediately follows: a trailing `\\`
/// is doubled so it cannot escape that tag.
pub(crate) fn escape_data_before_tag(text: &str) -> String {
    escape(text)
}

/// Numeric payload of a [`ReportValue`]; non-finite and absent values are
/// absent.
fn value_f64(value: &ReportValue) -> Option<f64> {
    match value {
        ReportValue::Finite(v) => Some(*v),
        ReportValue::NonFinite(_) | ReportValue::Absent => None,
    }
}

/// Select the sole series or unique unlabeled aggregate. Missing or ambiguous
/// aggregates are omitted.
fn summary_series(entry: &MetricEntry) -> Option<&MetricSeries> {
    match crate::export::summary_series(&entry.series) {
        crate::export::SummarySeries::Selected(series) => Some(series),
        _ => None,
    }
}

/// Extract a present, finite stat value from a series.
///
/// A scalar exposes `value` and a counter exposes `total` as `avg` only,
/// matching the oracle's avg-only aggregate `MetricResult` so the other
/// columns render `N/A`; a histogram exposes `avg` and percentiles; a
/// distribution carries the full stat set; a block-accumulator ratio presents
/// its percentage as `avg`. Missing or non-finite fields are absent.
fn series_stat_value(series: &MetricSeries, key: &str) -> Option<f64> {
    match &series.stats {
        ReportStats::Distribution(dist) => match key {
            "avg" => dist.avg.as_ref().and_then(value_f64),
            "min" => dist.min.as_ref().and_then(value_f64),
            "max" => dist.max.as_ref().and_then(value_f64),
            "std" => dist.std.as_ref().and_then(value_f64),
            other => dist.percentiles.get(other).and_then(value_f64),
        },
        ReportStats::Scalar(scalar) => match key {
            "avg" => value_f64(&scalar.value),
            _ => None,
        },
        ReportStats::Counter(counter) => match key {
            "avg" => value_f64(&counter.total),
            _ => None,
        },
        ReportStats::Histogram(hist) => match key {
            "avg" => hist.avg.as_ref().and_then(value_f64),
            other => hist.percentiles.get(other).and_then(value_f64),
        },
        ReportStats::Ratio(ratio) => match key {
            "avg" => value_f64(&ratio.avg),
            _ => None,
        },
    }
}

/// The unique aggregate's `avg`; labeled breakdowns describe the same
/// requests and never add to that population.
fn metric_avg(report: &dyn ReportView, tag: &str) -> Option<f64> {
    let entry = report.metrics().get(tag)?;
    series_stat_value(summary_series(entry)?, "avg")
}

#[cfg(test)]
#[path = "console_txt/tests.rs"]
mod tests;
