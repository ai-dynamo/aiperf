// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `console_summary` event: the console exporters' print calls plus the
//! files every enabled exporter announced, published once after the
//! export plane ran so the parent can render the oracle's end-of-run summary
//! at its own terminal width.

use aiperf_core::model::report::aggregate_output::SummaryStat;
use aiperf_core::model::report::export_config::ExportConfig;
use aiperf_core::model::report::report_view::ReportView;
use aiperf_results::report::model::exporter::ExporterOutcome;
use aiperf_results::report::model::exporter::FileExport;
use {
    aiperf_core::protocol::runner_v2::ConsoleDurationV2,
    aiperf_core::protocol::runner_v2::ConsoleExportV2,
    aiperf_core::protocol::runner_v2::ConsoleSummaryV2,
    aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_BYTES,
    aiperf_core::protocol::runner_v2::PROTOCOL_V2,
    aiperf_core::protocol::runner_v2::RunEventKindV2, aiperf_core::protocol::runner_v2::RunEventV2,
    aiperf_core::protocol::runner_v2::console_summary_parts,
};
#[cfg(debug_assertions)]
use {
    aiperf_core::protocol::runner_v2::MAX_CONSOLE_SUMMARY_PARTS,
    aiperf_core::protocol::runner_v2::console_summary_parts_with_budget,
};
use {
    aiperf_results::rich::document::DocRenderable, aiperf_results::rich::document::Document,
    aiperf_results::rich::document::PrintCall,
};

use crate::capture::execute::live_publisher::LivePublisherInputs;

/// The end-of-run console output a run hands its parent.
#[derive(Debug, Clone, PartialEq)]
pub struct ConsoleSummary {
    /// The console exporters' print calls.
    pub document: Document,
    /// Announced files; published in oracle display order.
    pub files: Vec<FileExport>,
    /// The `.txt` artifact's name, which an oversized document's notice cites.
    pub console_txt_name: String,
    /// The `benchmark_duration` average for the trailer.
    pub duration: Option<ConsoleDurationV2>,
}

impl ConsoleSummary {
    /// Add files written outside the exporter plane.
    pub fn announce(&mut self, files: impl IntoIterator<Item = FileExport>) {
        self.files.extend(files);
    }

    /// The wire parts' inputs, with the announced files in oracle display
    /// order (equal positions keep their announcement order).
    fn into_parts(
        mut self,
    ) -> (
        Document,
        Vec<ConsoleExportV2>,
        String,
        Option<ConsoleDurationV2>,
    ) {
        self.files.sort_by_key(|file| file.order);
        let exports = self
            .files
            .into_iter()
            .map(|file| ConsoleExportV2 {
                label: file.label().to_owned(),
                file_name: file.file_name,
            })
            .collect();
        (self.document, exports, self.console_txt_name, self.duration)
    }
}

/// The record lane's files the oracle lists with the data exporters: raw
/// records (`export_level == RAW`) and per-request outputs
/// (`export_outputs_json`), as paths relative to the artifact directory.
#[must_use]
pub fn record_lane_files(
    artifacts: Option<&aiperf_core::config::model::artifacts::Artifacts>,
) -> Vec<FileExport> {
    let Some(artifacts) = artifacts else {
        return Vec::new();
    };
    let mut files = Vec::new();
    if let Some(raw) = &artifacts.raw_path {
        files.push(FileExport::raw_records(raw.clone()));
    }
    if let Some(outputs) = &artifacts.outputs_path {
        files.push(FileExport::outputs_json(outputs.clone()));
    }
    files
}

/// Build the summary, or `None` where the oracle prints none: a report
/// without metrics, or one where no request succeeded and some failed
/// (the oracle's `_print_post_benchmark_info_and_metrics`).
#[must_use]
pub fn console_summary(
    report: &dyn ReportView,
    export: &ExportConfig,
    outcomes: &[ExporterOutcome],
) -> Option<ConsoleSummary> {
    let summary = aiperf_results::export::summary_observation(report, export.visibility);
    if !has_console_results(&summary) {
        return None;
    }
    let duration = summary
        .metrics
        .get("benchmark_duration")
        .and_then(|metric| {
            metric
                .stats
                .get(&SummaryStat::Avg)
                .map(|value| ConsoleDurationV2 {
                    value: *value,
                    unit: metric.unit.clone(),
                })
        });
    // `ExporterManager.export_console`'s opening line.
    aiperf_core::oracle_log!(aiperf_core::model::report::oracle_log::records::ExportingConsoleData);
    // The oracle lists every enabled exporter's file whatever its outcome.
    Some(ConsoleSummary {
        document: aiperf_results::export::console_txt::console_document(
            report,
            &export.console_txt,
            export.visibility,
        ),
        files: outcomes
            .iter()
            .flat_map(|outcome| outcome.file_exports.iter().cloned())
            .collect(),
        console_txt_name: aiperf_results::export::console_txt::console_txt_file_name(
            &export.console_txt,
        ),
        duration,
    })
}

fn has_console_results(
    summary: &aiperf_core::model::report::aggregate_output::RunSummaryObservation,
) -> bool {
    if summary.metrics.is_empty() {
        return false;
    }
    let total = |tag: &str| {
        summary
            .metrics
            .get(tag)
            .and_then(|metric| metric.stats.get(&SummaryStat::Avg))
            .copied()
            .unwrap_or(0.0)
    };
    !(total("request_count") == 0.0 && total("error_request_count") > 0.0)
}

/// Queue `summary` on the run's reliable stdout channel ahead of the
/// terminal, as consecutive frame-sized parts. A document above
/// [`MAX_CONSOLE_SUMMARY_BYTES`] is replaced by a notice naming the `.txt`
/// artifact, which always holds the full render. Presentation only: a full or
/// closed queue is logged, never a run failure.
pub fn publish_console_summary(
    publisher: &LivePublisherInputs,
    benchmark_id: &str,
    summary: ConsoleSummary,
) {
    let (document, exports, console_txt_name, mut duration) = summary.into_parts();
    let json = match encode_bounded(&document, &console_txt_name) {
        Ok(json) => json,
        Err(error) => {
            tracing::warn!(%error, "console summary could not be encoded");
            return;
        }
    };
    let parts = slice_parts_for_wire(&json);
    let count = u32::try_from(parts.len()).unwrap_or(u32::MAX);
    let drop_tail = drop_tail_part_for_test();
    let mut exports = Some(exports);
    for (index, part) in (0u32..).zip(parts) {
        let last = index + 1 == count;
        if last && drop_tail {
            // Trusted test opt-in: leave the tail part unsent, simulating a
            // part this child could not queue.
            break;
        }
        let event = ConsoleSummaryV2 {
            protocol_version: PROTOCOL_V2,
            event: RunEventKindV2::ConsoleSummary,
            sequence: 0,
            benchmark_id: benchmark_id.to_owned(),
            part: index,
            parts: count,
            document: part.to_owned(),
            exports: if last {
                exports.take().unwrap_or_default()
            } else {
                Vec::new()
            },
            duration: if last { duration.take() } else { None },
        };
        // Sequence and enqueue are one step, so a concurrently published
        // frame can never overtake this part's sequence on the wire.
        if let Err(outcome) = publisher
            .events
            .enqueue_reliable_with(&publisher.sequencer, |sequence| {
                RunEventV2::ConsoleSummary(ConsoleSummaryV2 { sequence, ..event })
            })
        {
            tracing::debug!(?outcome, "console_summary part was not queued");
            return;
        }
    }
}

/// Slice `json` into the wire parts. Production uses the protocol's 128 KiB
/// budget; a debug build honors the trusted test opt-in
/// `AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES` so an ordinary-size summary can
/// drive the parent's multi-part reassembly end to end.
#[cfg(not(debug_assertions))]
fn slice_parts_for_wire(json: &str) -> Vec<&str> {
    console_summary_parts(json)
}

/// Debug-build variant honoring `AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES`. The
/// budget is floored so the parts cannot outnumber
/// [`MAX_CONSOLE_SUMMARY_PARTS`] (whose violation fails the parent closed,
/// the opposite of what these tests exercise).
#[cfg(debug_assertions)]
fn slice_parts_for_wire(json: &str) -> Vec<&str> {
    let part_bytes = std::env::var("AIPERF_TEST_CONSOLE_SUMMARY_PART_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok());
    match part_bytes {
        None => console_summary_parts(json),
        Some(part_bytes) => {
            let min_budget = json.len().div_ceil(MAX_CONSOLE_SUMMARY_PARTS as usize);
            console_summary_parts_with_budget(json, part_bytes.max(min_budget))
        }
    }
}

/// Trusted debug-build test opt-in: with `AIPERF_TEST_CONSOLE_SUMMARY_DROP_TAIL`
/// set, [`publish_console_summary`] leaves the final part unsent, standing in
/// for a part the child could not queue. Always false in production.
#[cfg(not(debug_assertions))]
fn drop_tail_part_for_test() -> bool {
    false
}

/// Debug-build variant reading `AIPERF_TEST_CONSOLE_SUMMARY_DROP_TAIL`.
#[cfg(debug_assertions)]
fn drop_tail_part_for_test() -> bool {
    std::env::var_os("AIPERF_TEST_CONSOLE_SUMMARY_DROP_TAIL").is_some_and(|value| !value.is_empty())
}

/// The document's JSON, or a notice in its place when it exceeds the cap.
fn encode_bounded(
    document: &Document,
    console_txt_name: &str,
) -> Result<String, aiperf_results::rich::error::RichError> {
    let json = document.to_json()?;
    if json.len() <= MAX_CONSOLE_SUMMARY_BYTES {
        return Ok(json);
    }
    tracing::warn!(
        bytes = json.len(),
        limit = MAX_CONSOLE_SUMMARY_BYTES,
        "console summary exceeds the event limit; printing a notice instead"
    );
    let mut notice = Document::new();
    notice.push(PrintCall::new(vec![DocRenderable::markup(format!(
        "\n[yellow]The console summary is too large to stream; see {}.[/yellow]",
        aiperf_results::rich::markup::escape_tags(console_txt_name)
    ))]));
    notice.to_json()
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::report::report_output::MetricEntry;
    use aiperf_core::model::report::report_output::MetricSeries;
    use aiperf_core::model::report::report_output::ReportCounterStats;
    use aiperf_core::model::report::report_output::ReportStats;
    use aiperf_core::model::report::report_output::ReportValue;
    use {
        aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::NativeReport,
    };

    fn counter(total: f64) -> MetricEntry {
        MetricEntry {
            metric_type: "counter",
            unit: "requests".to_owned(),
            group: "none",
            higher_is_better: false,
            series: vec![MetricSeries {
                labels: None,
                endpoint_url: None,
                stats: ReportStats::Counter(ReportCounterStats {
                    total: ReportValue::Finite(total),
                    rate: None,
                    rate_avg: None,
                    rate_min: None,
                    rate_max: None,
                    rate_std: None,
                }),
                timeslices: Vec::new(),
            }],
        }
    }

    fn report(successes: Option<f64>, errors: Option<f64>) -> NativeReport {
        let mut report = NativeReport::new(&AccumulatorSummary::new(), None);
        for (tag, total) in [
            ("request_count", successes),
            ("error_request_count", errors),
        ] {
            if let Some(total) = total {
                report.metrics.insert(tag.to_owned(), counter(total));
            }
        }
        report
    }

    #[test]
    fn summary_follows_the_oracle_print_conditions() {
        let export = ExportConfig::default();
        let prints = |report: &NativeReport| console_summary(report, &export, &[]).is_some();
        assert!(!prints(&report(None, None)), "no records");
        assert!(
            !prints(&report(Some(0.0), Some(3.0))),
            "all requests failed"
        );
        assert!(!prints(&report(None, Some(3.0))), "only failures recorded");
        assert!(prints(&report(Some(5.0), Some(3.0))), "partial failures");
        assert!(prints(&report(Some(5.0), None)), "clean run");
    }

    #[test]
    fn an_oversized_document_becomes_a_notice() {
        let mut document = Document::new();
        document.push(PrintCall::new(vec![DocRenderable::markup(
            "x".repeat(MAX_CONSOLE_SUMMARY_BYTES),
        )]));
        let json = encode_bounded(&document, "run_console.txt").unwrap();
        assert!(json.len() < 1024, "{json}");
        assert!(json.contains("too large to stream; see run_console.txt."));
        let small = Document::new();
        assert_eq!(
            encode_bounded(&small, "unused").unwrap(),
            small.to_json().unwrap()
        );
    }
}
