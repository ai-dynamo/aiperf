// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Warning and diagnostic prints: the incomplete-results block
//! (`ExporterManager._render_incomplete_results_warning`), API-error insight
//! panels (`ConsoleApiErrorExporter`), the error summary table
//! (`ConsoleErrorExporter`), the usage-discrepancy and OSL-mismatch panels
//! (`ConsoleUsageDiscrepancyExporter`, `ConsoleOSLMismatchExporter`), and the
//! multi-turn truncation notice (`ConsoleTruncationNoticeExporter`).

use crate::rich::document::{DocRenderable, DocRow, PrintCall};
use crate::rich::text::Justify;
use aiperf_core::cpython_compat::repr::{
    float_format_g, integral_float_str, value_is_falsy, value_str,
};
use aiperf_core::fsio::number_format::{comma_int, comma_u64};
use aiperf_core::model::report::export_config::ConsoleTxtExportConfig;
use aiperf_core::model::report::report_view::ReportView;

use super::{
    column, escape_data, escape_data_before_tag, metric_avg, notice_panel, print_blank,
    print_markup, print_newline, print_object, titled_table, warning_panel,
};

/// The oracle's incomplete-results block (`_print_incomplete_results_warning`)
/// for an incomplete run, cancelled ones included (every incomplete
/// native report resolves a reason).
pub(super) fn incomplete_results(prints: &mut Vec<PrintCall>, report: &dyn ReportView) {
    let Some(reason) = report.run_summary().effective_incomplete_reason() else {
        return;
    };
    prints.push(print_newline());
    prints.push(print_markup(format!(
        "[bold red]NVIDIA AIPerf | INCOMPLETE RESULTS[/bold red]\n\
         [yellow]{}[/yellow]\n\
         [yellow]These metrics were computed over a subset of the run and \
         must not be compared against complete runs.[/yellow]",
        escape_data_before_tag(reason)
    )));
}

/// One detected API-error insight (`ErrorInsight`).
struct ErrorInsight {
    title: &'static str,
    problem: &'static str,
    causes: &'static [&'static str],
    investigation: &'static [&'static str],
    fixes: &'static [&'static str],
}

impl ErrorInsight {
    /// `ConsoleApiErrorExporter._format_text`; every investigation line is
    /// numbered `1.` exactly as the oracle prints it.
    fn markup(&self) -> String {
        format!(
            "[bold]{}[/bold]\n\n\
             [bold]Possible Causes:[/bold]\n  • {}\n\n\
             [bold]Investigation Steps:[/bold]\n  1. {}\n\n\
             [bold]Suggested Fixes:[/bold]\n  • {}",
            self.problem,
            self.causes.join("\n  • "),
            self.investigation.join("\n  1. "),
            self.fixes.join("\n  • "),
        )
    }
}

/// Python `str(backend_msg or raw_msg)`: coerce any truthy JSON message,
/// falling back to the raw body for absent or falsy messages.
fn error_blob(raw: &str) -> String {
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(raw)
        && let Some(message) = map.get("message")
        && !value_is_falsy(message)
    {
        return value_str(message);
    }
    raw.to_string()
}

/// `MaxCompletionTokensDetector`: a blob containing `extra_forbidden`,
/// `max_completion_tokens`, and `Extra inputs are not permitted`.
fn detect_max_completion_tokens(report: &dyn ReportView) -> Option<ErrorInsight> {
    report.errors().iter().find_map(|error| {
        let blob = error_blob(&error.message);
        (blob.contains("extra_forbidden")
            && blob.contains("max_completion_tokens")
            && blob.contains("Extra inputs are not permitted"))
        .then_some(ErrorInsight {
            title: "Unsupported Parameter: max_completion_tokens",
            problem: "The backend rejected 'max_completion_tokens'. This backend only supports 'max_tokens'.",
            causes: &[
                "AIPerf generated 'max_completion_tokens' due to --output-tokens-mean.",
                "The backend rejects 'max_completion_tokens' because it only supports 'max_tokens'.",
            ],
            investigation: &[
                "Inspect request payloads in profile_export.jsonl.",
                "Check the backend's supported parameters.",
            ],
            fixes: &[
                "Remove --output-tokens-mean.",
                "Or use --extra-inputs \"max_tokens:<value>\".",
                "Or run AIPerf with '--use-legacy-max-tokens' to force use of the legacy 'max_tokens' field instead of 'max_completion_tokens'.",
            ],
        })
    })
}

/// `ConsoleApiErrorExporter`: one panel per matching detector.
pub(super) fn api_errors(prints: &mut Vec<PrintCall>, report: &dyn ReportView) {
    if let Some(insight) = detect_max_completion_tokens(report) {
        prints.push(print_blank());
        prints.push(print_object(DocRenderable::Panel(warning_panel(
            insight.title,
            DocRenderable::markup(insight.markup()),
        ))));
    }
}

/// `ConsoleErrorExporter`: a red-titled table with yellow cells, `N/A` for a
/// missing (or zero) code and an empty type, comma-grouped counts.
pub(super) fn error_summary(prints: &mut Vec<PrintCall>, report: &dyn ReportView) {
    if report.errors().is_empty() {
        return;
    }
    let mut table = titled_table("[red]NVIDIA AIPerf | Error Summary[/red]");
    table.columns = vec![
        column("Code", Justify::Right, Some("yellow")),
        column("Type", Justify::Right, Some("yellow")),
        column("Message", Justify::Left, Some("yellow")),
        column("Count", Justify::Right, Some("yellow")),
    ];
    for error in report.errors() {
        let code = match error.code {
            Some(code) if code != 0 => code.to_string(),
            _ => "[dim]N/A[/dim]".to_string(),
        };
        let error_type = if error.error_type.is_empty() {
            "[dim]N/A[/dim]".to_string()
        } else {
            escape_data(&error.error_type)
        };
        table.rows.push(DocRow::new(vec![
            DocRenderable::markup(code),
            DocRenderable::markup(error_type),
            DocRenderable::markup(escape_data(&error.message)),
            DocRenderable::markup(comma_int(error.count as i64)),
        ]));
    }
    prints.push(print_newline());
    prints.push(print_object(DocRenderable::Table(table)));
}

/// `(count, total, percentage)` for a warning counter over `request_count`,
/// absent when either is zero (oracle `not metric.avg` / `not total`).
fn warning_population(report: &dyn ReportView, tag: &str) -> Option<(i64, i64, f64)> {
    let average = metric_avg(report, tag)?;
    if average <= 0.0 {
        return None;
    }
    let count = average.trunc() as i64;
    let total = metric_avg(report, "request_count")
        .map(|value| value.trunc() as i64)
        .filter(|&total| total != 0)?;
    Some((count, total, count as f64 / total as f64 * 100.0))
}

/// `ConsoleUsageDiscrepancyExporter`.
pub(super) fn usage_discrepancy(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
) {
    let Some((count, total, percentage)) = warning_population(report, "usage_discrepancy_count")
    else {
        return;
    };
    let threshold = float_format_g(cfg.usage_diff_threshold_pct);
    let body = format!(
        "[bold]{count} of {total} requests ({percentage:.1}%) show a difference exceeding {threshold}% between:[/bold]\n\
         \x20 - API-reported usage tokens (from 'usage' field)\n\
         \x20 - Client-computed token counts (from tokenization)\n\
         \n\
         [bold]Possible Causes:[/bold]\n\
         \x20 - Different tokenization methods (API vs client)\n\
         \x20 - API special tokens or preprocessing\n\
         \n\
         [bold]Investigation Steps:[/bold]\n\
         \x20 1. Review [cyan]profile_export.jsonl[/cyan] for per-request [cyan]usage_*_diff_pct[/cyan] values\n\
         \x20 2. Verify client tokenizer matches the model's tokenizer\n\
         \x20 3. Use server token counts: [green]--use-server-token-count[/green] (disables client tokenization and diff metrics)\n\
         \x20 4. Adjust threshold: [green]AIPERF_METRICS_USAGE_PCT_DIFF_THRESHOLD={threshold}[/green]",
        count = comma_int(count),
        total = comma_int(total),
    );
    prints.push(print_blank());
    prints.push(print_object(DocRenderable::Panel(warning_panel(
        "Token Count Discrepancy Warning",
        DocRenderable::markup(body),
    ))));
}

/// `ConsoleOSLMismatchExporter`.
pub(super) fn osl_mismatch(
    prints: &mut Vec<PrintCall>,
    report: &dyn ReportView,
    cfg: &ConsoleTxtExportConfig,
) {
    let Some((count, total, percentage)) = warning_population(report, "osl_mismatch_count") else {
        return;
    };
    let average = metric_avg(report, "osl_mismatch_diff_pct")
        .map_or_else(|| "N/A".to_string(), |diff| format!("{diff:.1}%"));
    let pct = float_format_g(cfg.osl_mismatch_threshold_pct);
    let max_tokens = integral_float_str(cfg.osl_mismatch_max_tokens);
    let full_length_count =
        metric_avg(report, "osl_mismatch_full_length_count").map(|value| value.trunc() as i64);
    let why = osl_mismatch_why(count, full_length_count);
    // The newline lives on the option so dropping it does not leave a blank
    // Fix Options row. The tip stays unless every mismatch reached full length
    // and `ignore_eos` is already set (issue #1870).
    let ignore_eos_option = if cfg.end_conversation_on_truncation {
        "  - [dim]--extra-inputs ignore_eos:true is not suggested: with \
         --end-conversation-on-truncation on, it would end every conversation \
         after its first turn[/dim]\n"
    } else if cfg.ignore_eos && full_length_count.is_some_and(|full| full >= count) {
        ""
    } else {
        "  - [green]--extra-inputs ignore_eos:true[/green] - Generate until \
         max_tokens (vLLM, TensorRT-LLM)\n"
    };
    let body = format!(
        "[bold]{count} of {total} requests ({percentage:.1}%) have output length differing from requested by more than the threshold.[/bold]\n\
         [bold]Threshold (tokens):[/bold] min(requested x {pct}%, {max_tokens})\n\
         [bold]Average mismatch:[/bold] {average}\n\
         \n\
         [bold]Why:[/bold] {why}\n\
         \n\
         [bold]Fix Options:[/bold]\n\
         {ignore_eos_option}\
         \x20 - [green]--extra-inputs min_tokens:<N>[/green] - Set minimum output length (vLLM, TensorRT-LLM, SGLang)\n\
         \x20 - [green]--use-server-token-count[/green] - Use server-reported token counts if tokenizer mismatch suspected\n\
         \n\
         [bold]Diagnostics:[/bold]\n\
         \x20 - Review [cyan]profile_export.jsonl[/cyan] -> [cyan]osl_mismatch_diff_pct[/cyan] for per-request values\n\
         \x20 - Adjust: [green]AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD={pct}[/green]\n\
         \x20 - Adjust: [green]AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD={max_tokens}[/green]",
        count = comma_int(count),
        total = comma_int(total),
    );
    prints.push(print_blank());
    prints.push(print_object(DocRenderable::Panel(warning_panel(
        "Output Sequence Length Mismatch Warning",
        DocRenderable::markup(body),
    ))));
}

/// Why text for the OSL panel.
///
/// `full_length_count` is the number of mismatches whose
/// `usage.completion_tokens` reached the requested length. Zero and `None`
/// keep the early-EOS line. A positive count says server usage reached or
/// exceeded the request, without claiming the received text re-encoded to a
/// different token count: the aggregate does not establish that.
fn osl_mismatch_why(mismatch_count: i64, full_length_count: Option<i64>) -> String {
    let stopped_early = "Server hit EOS token before reaching requested output length.";
    let Some(full_length_count) = full_length_count.filter(|&count| count > 0) else {
        return stopped_early.to_string();
    };
    if full_length_count >= mismatch_count {
        return "Server usage reached or exceeded the requested output length.".to_string();
    }
    format!(
        "{stopped_early}\nFor {} of these requests, server usage instead reached or exceeded the requested output length.",
        comma_int(full_length_count)
    )
}

/// `ConsoleTruncationNoticeExporter`: how many multi-turn conversations ended
/// early on a truncated turn and how many turns were never sent. Shown only
/// when at least one conversation ended early (`if not ended: return`).
pub(super) fn truncation_notice(prints: &mut Vec<PrintCall>, report: &dyn ReportView) {
    let summary = report.run_summary();
    let Some(ended) = summary
        .conversations_ended_on_truncation
        .filter(|&ended| ended != 0)
    else {
        return;
    };
    let skipped = summary.turns_skipped_on_truncation.unwrap_or(0);
    let body = format!(
        "[bold]{}[/bold] conversations ended early after a turn was truncated at the \
         output-token cap; [bold]{}[/bold] remaining turns were skipped.\n\
         Each truncated turn is still measured. Raise --osl (or the dataset's max_tokens) \
         to complete more conversations, or pass --no-end-conversation-on-truncation to \
         send every turn.",
        comma_u64(ended),
        comma_u64(skipped),
    );
    prints.push(print_blank());
    prints.push(print_object(DocRenderable::Panel(notice_panel(
        "Conversations Ended on Truncation",
        DocRenderable::markup(body),
    ))));
}
