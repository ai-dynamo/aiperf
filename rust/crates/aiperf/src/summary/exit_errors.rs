// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The failed-run exit-errors panel the oracle prints before exit
//! (`_print_exit_errors_and_log_file` over
//! `print_exit_errors`): a blank line, the red
//! `AIPerf System Exit Errors` panel, the `Log File` line, and a closing
//! blank line, on a default (unwidened) console.
//!
//! The native run has no service or exception model, so each terminal
//! diagnostic maps onto the oracle's `ExitErrorInfo` as: `service_id` = the
//! failure stage's wire name (`"N/A"` without a stage), `operation` = the
//! diagnostic code, `error_details.type` = `None` (prints `Unknown`),
//! `message` = the diagnostic message, `cause` = `None`, `details` = the
//! diagnostic path.
//!
//! Grouping follows `_group_errors_by_details`: a dict keyed by
//! `ErrorDetails`, whose equality is `(code, type, message)`. With `code` and
//! `type` always `None`, errors group by message alone, in first-seen order,
//! and the group shows the FIRST error's details (a dict keeps its first key).
//!
//! The oracle's tokenizer special case (`_handle_tokenizer_errors`) has no
//! native exception `cause_chain`; it is ported as
//! [`crate::summary::tokenizer_guidance`], which classifies the native
//! resolution message and prints a guidance panel for each tokenizer failure
//! instead of listing it in this panel.
//!
//! The log path is escaped; the oracle interpolates it raw, so a `[tag]` in
//! the path would be consumed as markup there. Without markup characters the
//! output is byte-identical (`exit_error_cases.json.zst`).

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use aiperf_core::protocol::runner_v2::{DiagnosticV2, FailureStageV2};
use aiperf_results::rich::align::AlignMethod;
use aiperf_results::rich::document::{DocPanel, DocRenderable, DocText, Document, PrintCall};
use aiperf_results::rich::markup::escape;

use super::textwrap::fill;

const TITLE: &str = "AIPerf System Exit Errors";
/// `textwrap.fill(..., subsequent_indent=" " * 11)`.
const WRAP_INDENT: &str = "           ";

/// One oracle `ExitErrorInfo` with the fields the panel reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExitError<'a> {
    /// `service_id`; `None` prints `N/A`.
    pub service_id: Option<&'a str>,
    /// `operation`.
    pub operation: &'a str,
    /// `error_details.message`.
    pub message: &'a str,
    /// `error_details.details`.
    pub details: Option<&'a str>,
}

/// `FailureStageV2`'s snake_case wire name.
fn stage_name(stage: FailureStageV2) -> &'static str {
    match stage {
        FailureStageV2::Protocol => "protocol",
        FailureStageV2::Validation => "validation",
        FailureStageV2::Preparation => "preparation",
        FailureStageV2::Execution => "execution",
        FailureStageV2::Reporting => "reporting",
    }
}

/// The service the oracle names for the exit errors its own controller
/// raises (no profile results, all requests failed).
pub(crate) const ORACLE_CONTROLLER_SERVICE: &str = "system_controller";

/// The exit-errors panel and log-file trailer for a failed run's terminal
/// `stage` and `diagnostics`, wrapped for a `console_width` console.
/// `log_file` is printed as given (the caller resolves it).
///
/// Tokenizer resolution failures are rendered as their own guidance panels
/// before this one and are left out of it, as `_handle_tokenizer_errors` does
/// with the errors it displays.
pub(crate) fn exit_errors_document(
    stage: Option<FailureStageV2>,
    service: Option<&str>,
    diagnostics: &[DiagnosticV2],
    console_width: usize,
    log_file: &Path,
) -> Document {
    let mut document = Document::new();
    let mut remaining: Vec<&DiagnosticV2> = Vec::with_capacity(diagnostics.len());
    let mut guidances = Vec::new();
    let mut displayed: BTreeSet<&str> = BTreeSet::new();
    for diagnostic in diagnostics {
        match crate::summary::tokenizer_guidance::guidance_for(diagnostic) {
            Some(guidance) => {
                // `_handle_tokenizer_errors` shows a repeated failure once.
                if displayed.insert(diagnostic.message.as_str()) {
                    guidances.push(guidance);
                }
            }
            None => remaining.push(diagnostic),
        }
    }
    for print in crate::summary::tokenizer_guidance::guidance_document(guidances).prints {
        document.push(print);
    }
    let service_id = service.or(stage.map(stage_name));
    let errors: Vec<ExitError<'_>> = remaining
        .iter()
        .filter(|diagnostic| {
            diagnostic.code != "distributed_run_failed"
                || !remaining.iter().any(|other| {
                    other.code != "distributed_run_failed"
                        && other.message == diagnostic.message
                        && other.path == diagnostic.path
                })
        })
        .map(|diagnostic| {
            let is_all_failed = diagnostic.code == "all_requests_failed";
            ExitError {
                service_id: if is_all_failed {
                    Some(ORACLE_CONTROLLER_SERVICE)
                } else {
                    service_id
                },
                operation: if is_all_failed {
                    "export_results"
                } else {
                    &diagnostic.code
                },
                message: &diagnostic.message,
                details: diagnostic.path.as_deref(),
            }
        })
        .collect();
    for print in exit_errors_document_for(&errors, console_width, log_file).prints {
        document.push(print);
    }
    document
}

/// `_print_exit_errors_and_log_file` over arbitrary exit errors.
///
/// Like the oracle, with no errors the panel (and its leading blank line) is
/// skipped but the `Log File` line and closing blank line still print.
pub(crate) fn exit_errors_document_for(
    errors: &[ExitError<'_>],
    console_width: usize,
    log_file: &Path,
) -> Document {
    let mut document = Document::new();
    if !errors.is_empty() {
        document.push(PrintCall::new(Vec::new()));
        document.push(PrintCall::new(vec![panel(errors, console_width)]));
    }
    document.push(PrintCall::new(vec![DocRenderable::markup(format!(
        "[bold green]Log File:[/bold green] [cyan]{}[/cyan]",
        escape(&log_file.display().to_string())
    ))]));
    document.push(PrintCall::new(Vec::new()));
    document
}

/// `Text.assemble(...)` accumulator: plain text plus non-empty spans.
struct Assembled {
    plain: String,
    len: usize,
    spans: Vec<(usize, usize, String)>,
}

impl Assembled {
    fn push(&mut self, text: &str, style: Option<&str>) {
        let len = text.chars().count();
        // `Text.append` ignores empty text, so it records no span.
        if len == 0 {
            return;
        }
        if let Some(style) = style {
            self.spans
                .push((self.len, self.len + len, style.to_string()));
        }
        self.plain.push_str(text);
        self.len += len;
    }

    /// `_format_field(label, value, prefix)`.
    fn field(&mut self, prefix: &str, label: &str, value: &str) {
        self.push(&format!("{prefix}{label}: "), Some("bold yellow"));
        self.push(value, Some("bold"));
    }
}

/// `_format_services`.
fn format_services(services: &BTreeSet<&str>) -> String {
    let sorted: Vec<&str> = services.iter().copied().collect();
    match sorted.len() {
        1 => sorted[0].to_string(),
        count @ 2..=3 => format!("{count} services: {}", sorted.join(", ")),
        count => format!("{count} services: {}, etc.", sorted[..2].join(", ")),
    }
}

fn panel(errors: &[ExitError<'_>], console_width: usize) -> DocRenderable {
    // Groups keyed by message in first-seen order; the first error supplies
    // the displayed details. The index makes grouping linear in the number of
    // errors rather than a scan of every group per error.
    let mut groups: Vec<Vec<&ExitError<'_>>> = Vec::new();
    let mut group_index: HashMap<&str, usize> = HashMap::new();
    for error in errors {
        match group_index.get(error.message) {
            Some(&index) => groups[index].push(error),
            None => {
                group_index.insert(error.message, groups.len());
                groups.push(vec![error]);
            }
        }
    }

    let wrap_width = console_width.saturating_sub(15).max(20);
    let wrap = |text: &str| fill(text, wrap_width, WRAP_INDENT);

    let mut text = Assembled {
        plain: String::new(),
        len: 0,
        spans: Vec::new(),
    };
    let group_count = groups.len();
    for (index, group) in groups.iter().enumerate() {
        let first = group[0];
        let operations: BTreeSet<&str> = group.iter().map(|e| e.operation).collect();
        let services: BTreeSet<&str> = group
            .iter()
            .map(|e| e.service_id.unwrap_or("N/A"))
            .collect();
        let operation = if operations.len() == 1 {
            first.operation
        } else {
            "Multiple Operations"
        };
        let service_label = if services.len() > 1 {
            "Services"
        } else {
            "Service"
        };

        text.field("• ", service_label, &format_services(&services));
        text.push("\n", None);
        text.field("   ", "Operation", operation);
        text.push("\n", None);
        text.field("   ", "Error", "Unknown");
        text.push("\n", None);
        text.field("   ", "Reason", &wrap(first.message));
        if let Some(details) = first.details.filter(|details| !details.is_empty()) {
            text.push("\n", None);
            text.field("   ", "Details", &wrap(details));
        }
        if index + 1 < group_count {
            text.push("\n\n", None);
        }
    }

    let mut body = DocText::new(text.plain);
    body.spans = text.spans;
    body.tab_size = Some(8);
    let mut panel = DocPanel::new(DocRenderable::Text(body));
    panel.border_style = Some("bold red".to_string());
    panel.title = Some(Box::new(DocRenderable::markup(TITLE)));
    panel.title_align = AlignMethod::Left;
    DocRenderable::Panel(panel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::rich::color::ColorSystem;
    use aiperf_results::rich::document::RenderTarget;

    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        errors: Vec<CaseError>,
        log_file: String,
        documents: std::collections::BTreeMap<String, serde_json::Value>,
        renders: Vec<Render>,
    }

    #[derive(serde::Deserialize)]
    struct CaseError {
        service_id: Option<String>,
        operation: String,
        message: String,
        details: Option<String>,
    }

    #[derive(serde::Deserialize)]
    struct Render {
        mode: String,
        width: usize,
        output: String,
    }

    fn target(mode: &str, width: usize) -> RenderTarget {
        let (color_system, is_terminal) = match mode {
            "ansi" => (Some(ColorSystem::Standard), true),
            "ansi_256" => (Some(ColorSystem::EightBit), true),
            "nontty" => (None, false),
            other => panic!("unknown mode {other}"),
        };
        RenderTarget {
            width,
            color_system,
            no_color: false,
            is_terminal,
        }
    }

    fn cases() -> Vec<Case> {
        serde_json::from_str(&crate::fixture_archive::decode_str(include_bytes!(
            "exit_error_cases.json.zst"
        )))
        .expect("cases json")
    }

    #[test]
    fn exit_error_cases_are_oracle_exact() {
        let cases = cases();
        assert!(cases.len() >= 10, "only {} cases", cases.len());
        let mut renders = 0;
        for case in &cases {
            let errors: Vec<ExitError<'_>> = case
                .errors
                .iter()
                .map(|e| ExitError {
                    service_id: e.service_id.as_deref(),
                    operation: &e.operation,
                    message: &e.message,
                    details: e.details.as_deref(),
                })
                .collect();
            let log_file = Path::new(&case.log_file);
            for (width, expected) in &case.documents {
                let width: usize = width.parse().expect("width key");
                let document = exit_errors_document_for(&errors, width, log_file);
                assert_eq!(
                    &serde_json::to_value(&document).expect("encode"),
                    expected,
                    "{}: document at {width}",
                    case.name
                );
            }
            for render in &case.renders {
                let document = exit_errors_document_for(&errors, render.width, log_file);
                let output = document
                    .render(&target(&render.mode, render.width))
                    .expect("render");
                assert_eq!(
                    output, render.output,
                    "{}: {} at {}",
                    case.name, render.mode, render.width
                );
                renders += 1;
            }
        }
        assert!(renders >= 60, "only {renders} renders checked");
    }

    #[test]
    fn diagnostics_map_to_stage_and_code() {
        let diagnostics = vec![
            DiagnosticV2 {
                code: "invalid_value".to_string(),
                message: "concurrency must be at least 1".to_string(),
                path: Some("/phases/profiling/concurrency".to_string()),
            },
            DiagnosticV2 {
                code: "missing_field".to_string(),
                message: "model is required".to_string(),
                path: None,
            },
        ];
        let log_file = Path::new("/tmp/run/logs/aiperf.log");
        let document = exit_errors_document(
            Some(FailureStageV2::Validation),
            None,
            &diagnostics,
            80,
            log_file,
        );
        let expected = exit_errors_document_for(
            &[
                ExitError {
                    service_id: Some("validation"),
                    operation: "invalid_value",
                    message: "concurrency must be at least 1",
                    details: Some("/phases/profiling/concurrency"),
                },
                ExitError {
                    service_id: Some("validation"),
                    operation: "missing_field",
                    message: "model is required",
                    details: None,
                },
            ],
            80,
            log_file,
        );
        assert_eq!(document, expected);

        let unstaged = exit_errors_document(None, None, &diagnostics[1..], 80, log_file);
        let output = unstaged.render(&target("nontty", 80)).expect("render");
        assert!(output.contains("• Service: N/A"), "{output}");
    }

    #[test]
    fn tokenizer_failures_render_as_guidance_panels_and_leave_the_exit_panel() {
        let log_file = Path::new("/tmp/run/logs/aiperf.log");
        let tokenizer = DiagnosticV2 {
            code: "preparation_failed".to_string(),
            message: "resolving tokenizer repository \"tiiuae/falcon-180B\"@\"main\": dataset \
                      download returned HTTP 403: gated repo"
                .to_string(),
            path: None,
        };
        let other = DiagnosticV2 {
            code: "preparation_failed".to_string(),
            message: "results artifact root preflight failed".to_string(),
            path: None,
        };
        let document = exit_errors_document(
            Some(FailureStageV2::Preparation),
            None,
            &[tokenizer.clone(), other.clone()],
            80,
            log_file,
        );
        let output = document.render(&target("nontty", 80)).expect("render");
        // The guidance panel is printed, and the tokenizer diagnostic is not
        // repeated inside the generic exit-errors panel.
        assert!(output.contains("Gated Repository"), "{output}");
        assert!(output.contains("Possible Causes:"), "{output}");
        assert!(
            output.contains("Accept terms, then: hf auth login"),
            "{output}"
        );
        assert!(
            output.contains("results artifact root preflight failed"),
            "{output}"
        );
        assert!(
            !output.contains("dataset download returned HTTP 403"),
            "the tokenizer diagnostic must not also appear in the exit-errors panel: {output}"
        );

        // A run whose only failure is a tokenizer failure prints the guidance
        // panel and still prints the log file, with no empty exit-errors panel.
        let only = exit_errors_document(
            Some(FailureStageV2::Preparation),
            None,
            std::slice::from_ref(&tokenizer),
            80,
            log_file,
        );
        let output = only.render(&target("nontty", 80)).expect("render");
        assert!(output.contains("Gated Repository"), "{output}");
        assert!(!output.contains("AIPerf System Exit Errors"), "{output}");
        assert!(output.contains("Log File:"), "{output}");

        // `_handle_tokenizer_errors` shows a repeated failure once.
        let repeated = exit_errors_document(
            Some(FailureStageV2::Preparation),
            None,
            &[tokenizer.clone(), tokenizer],
            80,
            log_file,
        );
        let output = repeated.render(&target("nontty", 80)).expect("render");
        assert_eq!(
            output.matches("Gated Repository").count(),
            1,
            "a repeated tokenizer failure must print one panel: {output}"
        );
    }

    #[test]
    fn all_failed_exit_names_controller_export_operation() {
        let message = "All 4 inference request(s) failed. No successful responses were collected — check the server URL, endpoint path, and response format. See prior log output for per-request error details.";
        let log_file = Path::new("/tmp/run/logs/aiperf.log");
        let expected = exit_errors_document_for(
            &[ExitError {
                service_id: Some("system_controller"),
                operation: "export_results",
                message,
                details: None,
            }],
            80,
            log_file,
        );
        for distributed in [false, true] {
            let mut diagnostics = vec![DiagnosticV2 {
                code: "all_requests_failed".into(),
                message: message.into(),
                path: None,
            }];
            if distributed {
                diagnostics.insert(
                    0,
                    DiagnosticV2 {
                        code: "distributed_run_failed".into(),
                        message: message.into(),
                        path: None,
                    },
                );
            }
            let actual = exit_errors_document(
                Some(FailureStageV2::Reporting),
                None,
                &diagnostics,
                80,
                log_file,
            );
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn unrelated_diagnostics_never_hide_the_distributed_failure() {
        let envelope = DiagnosticV2 {
            code: "distributed_run_failed".into(),
            message: "controller lifecycle witness".into(),
            path: None,
        };
        for other in [
            DiagnosticV2 {
                code: "invalid_control".into(),
                message: "control channel rejected".into(),
                path: None,
            },
            DiagnosticV2 {
                code: "preparation_failed".into(),
                message: "resolving tokenizer repository \"tiiuae/falcon-180B\"@\"main\": \
                          dataset download returned HTTP 403: gated repo"
                    .into(),
                path: None,
            },
        ] {
            let document = exit_errors_document(
                Some(FailureStageV2::Execution),
                None,
                &[envelope.clone(), other],
                80,
                Path::new("logs/aiperf.log"),
            );
            let output = document.render(&target("nontty", 80)).expect("render");
            assert!(output.contains("controller lifecycle witness"), "{output}");
        }
    }

    #[test]
    fn log_path_markup_is_escaped() {
        let document = exit_errors_document(
            Some(FailureStageV2::Execution),
            None,
            &[DiagnosticV2 {
                code: "x".to_string(),
                message: "y".to_string(),
                path: None,
            }],
            80,
            Path::new("/tmp/[bold]run/logs/aiperf.log"),
        );
        let output = document.render(&target("nontty", 80)).expect("render");
        assert!(
            output.contains("Log File: /tmp/[bold]run/logs/aiperf.log\n"),
            "{output}"
        );
    }
}
