// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native graph explanation presentation boundary.

use std::fmt::Write as _;
use std::io::{self, Write};

use aiperf_workloads::graph::inspect::{GraphInspectionOptions, inspect_bundle};

use super::report::{
    GraphChannelTypeReport, GraphCommandError, GraphCommandErrorCode,
    GraphEdgeScheduleAnchorReport, GraphExplainReport, GraphIssueReport, GraphIssueSeverityReport,
    GraphNodeKindReport, GraphPlanReport, GraphReducerReport,
};
use super::{LoadedGraphInput, TextJsonFormat, sanitize_console_field};

/// Inspect one retained graph input and render its explanation report.
pub(super) fn run(
    input: LoadedGraphInput,
    output_format: TextJsonFormat,
) -> Result<(), GraphCommandError> {
    let LoadedGraphInput { source, prepared } = input;
    let inspection = inspect_bundle(&prepared.bundle, GraphInspectionOptions::default());
    let report = GraphExplainReport::from_inspection(source.display().to_string(), inspection);
    let stdout = io::stdout();
    emit_report(&report, output_format, &mut stdout.lock())
}

/// Render an explanation report with one final output write.
pub(super) fn emit_report<W: Write>(
    report: &GraphExplainReport,
    output_format: TextJsonFormat,
    output: &mut W,
) -> Result<(), GraphCommandError> {
    let rendered = match output_format {
        TextJsonFormat::Text => render_text(report),
        TextJsonFormat::Json => serde_json::to_string_pretty(report)
            .map(|mut text| {
                text.push('\n');
                text
            })
            .map_err(|cause| {
                output_error(report, "could not render graph explanation report", cause)
            })?,
    };
    output
        .write_all(rendered.as_bytes())
        .map_err(|cause| output_error(report, "could not write graph explanation report", cause))
}

fn output_error(
    report: &GraphExplainReport,
    message: &'static str,
    cause: impl Into<anyhow::Error>,
) -> GraphCommandError {
    GraphCommandError::with_cause(
        GraphCommandErrorCode::OutputWriteFailed,
        message,
        Some(report.input.source.clone()),
        cause.into(),
    )
}

/// Render the human-readable explanation.
///
/// The text report is line-oriented and every identifier it prints — node ids,
/// channel names, edge endpoints, trace ids, source path — is an authored
/// string, so each is sanitized for the console: an authored newline would
/// otherwise forge a line of the report and an authored escape sequence would
/// drive the reader's terminal. The JSON report is unaffected and keeps the
/// exact authored value.
fn render_text(report: &GraphExplainReport) -> String {
    let mut text = format!(
        "Input\n  source: {}\n  format: {}\n  roots: {}\n  nodes: {}\n  segments: {}\n",
        sanitize_console_field(&report.input.source),
        sanitize_console_field(&report.input.format),
        report.input.root_count,
        report.input.node_count,
        report.input.segment_count,
    );
    text.push_str("  Adapter warnings\n");
    render_issues(&mut text, 4, &report.input.adapter_warnings);
    text.push_str("  Bundle findings\n");
    render_issues(&mut text, 4, &report.input.bundle_findings);
    text.push_str("Traces\n");
    let mut wrote_wave_note = false;
    for program in &report.programs {
        let _ = writeln!(text, "Trace {}", sanitize_console_field(&program.trace_id));
        let _ = writeln!(
            text,
            "  driver: {}",
            sanitize_console_field(&program.driver)
        );
        let _ = writeln!(
            text,
            "  arrival offset: {}",
            program
                .arrival_offset_ns
                .map_or_else(|| "none".to_owned(), |value| value.to_string())
        );
        let _ = writeln!(text, "  warmup: {}", yes_no(program.has_warmup));
        let _ = writeln!(text, "  environment: {}", yes_no(program.has_environment));
        let _ = writeln!(text, "  replay: {}", yes_no(program.has_replay));
        render_plan(
            &mut text,
            "  Profiling plan",
            &program.profiling,
            &mut wrote_wave_note,
        );
        if let Some(warmup) = &program.warmup {
            render_plan(&mut text, "  Warmup plan", warmup, &mut wrote_wave_note);
        }
    }
    text
}

fn render_plan(
    text: &mut String,
    heading: &str,
    plan: &GraphPlanReport,
    wrote_wave_note: &mut bool,
) {
    let summary = &plan.summary;
    let _ = writeln!(text, "{heading}");
    let _ = writeln!(
        text,
        "    Counts: nodes={}, llm_nodes={}, tool_nodes={}, edges={}, channels={}",
        summary.node_count,
        summary.llm_node_count,
        summary.tool_node_count,
        summary.edge_count,
        summary.channel_count
    );
    text.push_str("    Nodes\n");
    if plan.topology.nodes.is_empty() {
        text.push_str("      - none\n");
    }
    for node in &plan.topology.nodes {
        let kind = match node.kind {
            GraphNodeKindReport::Llm => "llm",
            GraphNodeKindReport::Tool => "tool",
            GraphNodeKindReport::NoRequest => "no_request",
        };
        let inputs =
            join_or_dash(node.inputs.iter().map(|input| {
                format!("{}:{}", sanitize_console_field(&input.channel), input.count)
            }));
        let splices = join_or_dash(
            node.prompt_splice_channels
                .iter()
                .map(|channel| sanitize_console_field(channel)),
        );
        let streaming = node.streaming.map_or_else(|| "-".to_owned(), yes_no);
        let model = node
            .model_override
            .as_deref()
            .map_or_else(|| "-".to_owned(), sanitize_console_field);
        let tokens = node
            .max_tokens
            .map_or_else(|| "-".to_owned(), |value| value.to_string());
        let _ = writeln!(
            text,
            "      {} kind={} output={} inputs={} splices={} streaming={} model={} max_tokens={} node_min_start_delay_us={}",
            sanitize_console_field(&node.id),
            kind,
            sanitize_console_field(&node.output),
            inputs,
            splices,
            streaming,
            model,
            tokens,
            option_delay(node.min_start_delay_us)
        );
    }
    text.push_str("    Channels\n");
    if plan.topology.channels.is_empty() {
        text.push_str("      - none\n");
    }
    for channel in &plan.topology.channels {
        let _ = writeln!(
            text,
            "      {} type={} reducer={}",
            sanitize_console_field(&channel.name),
            channel_type_name(channel.channel_type),
            reducer_name(channel.reducer)
        );
    }
    text.push_str("    Edges\n");
    if plan.topology.edges.is_empty() {
        text.push_str("      - none\n");
    }
    for edge in &plan.topology.edges {
        let _ = writeln!(
            text,
            "      {} -> {} schedule={} completion_delay_us={} edge_min_start_delay_us={} dispatch_delay_us={} first_token_delay_us={}",
            sanitize_console_field(&edge.source),
            sanitize_console_field(&edge.target),
            schedule_anchor_name(edge.schedule_anchor),
            option_delay(edge.completion_delay_us),
            option_delay(edge.min_start_delay_us),
            option_delay(edge.dispatch_delay_us),
            option_delay(edge.first_token_delay_us)
        );
    }
    text.push_str("    Validation issues\n");
    render_issues(text, 6, &plan.issues);
    if let Some(waves) = &plan.readiness_waves {
        text.push_str("    Illustrative readiness waves\n");
        if !*wrote_wave_note {
            text.push_str(
                "      Waves are dependency levels, not runtime barriers or timing predictions.\n",
            );
            *wrote_wave_note = true;
        }
        for wave in waves {
            let _ = writeln!(
                text,
                "      wave {} trigger={} nodes={}",
                wave.wave,
                sanitize_console_field(&wave.trigger),
                wave.node_ids
                    .iter()
                    .map(|node_id| sanitize_console_field(node_id))
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
    } else if let Some(unavailable) = &plan.readiness_unavailable {
        let _ = writeln!(
            text,
            "    Illustrative readiness waves unavailable [{}]: {}",
            sanitize_console_field(&unavailable.code),
            sanitize_console_field(&unavailable.message)
        );
    }
}

fn render_issues(text: &mut String, indent: usize, issues: &[GraphIssueReport]) {
    let padding = " ".repeat(indent);
    if issues.is_empty() {
        let _ = writeln!(text, "{padding}- none");
        return;
    }
    for issue in issues {
        let severity = match issue.severity {
            GraphIssueSeverityReport::Error => "ERROR",
            GraphIssueSeverityReport::Warning => "WARNING",
        };
        let _ = writeln!(
            text,
            "{padding}- {severity} [{}]: {}",
            sanitize_console_field(&issue.code),
            sanitize_console_field(&issue.message)
        );
    }
}

fn join_or_dash(values: impl Iterator<Item = String>) -> String {
    let values = values.collect::<Vec<_>>();
    if values.is_empty() {
        "-".to_owned()
    } else {
        values.join(",")
    }
}

fn yes_no(value: bool) -> String {
    if value { "yes" } else { "no" }.to_owned()
}

fn channel_type_name(channel_type: GraphChannelTypeReport) -> &'static str {
    match channel_type {
        GraphChannelTypeReport::Text => "text",
        GraphChannelTypeReport::Messages => "messages",
    }
}

fn reducer_name(reducer: GraphReducerReport) -> &'static str {
    match reducer {
        GraphReducerReport::Overwrite => "overwrite",
        GraphReducerReport::AddMessages => "add_messages",
    }
}

fn schedule_anchor_name(anchor: GraphEdgeScheduleAnchorReport) -> &'static str {
    match anchor {
        GraphEdgeScheduleAnchorReport::Completion => "completion",
        GraphEdgeScheduleAnchorReport::Dispatch => "dispatch",
    }
}

fn option_delay(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_owned(), |delay| delay.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{self, Write};
    use std::sync::Arc;

    use aiperf_core::model::graph::driver::TraceDriverSpec;
    use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata};
    use aiperf_core::model::graph::model::{
        GraphRecord, GraphTracePlan, GraphTraceProgram, TraceRecord,
    };
    use aiperf_core::segment_store::layered::LayeredSegmentStore;
    use aiperf_workloads::graph::inspect::{GraphInspectionOptions, inspect_bundle};

    use super::{TextJsonFormat, emit_report};
    use crate::graph::report::{GraphExplainInputReport, GraphExplainReport, GraphValidateReport};
    use crate::graph::validate::emit_report as emit_validate_report;

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "persistent test failure",
            ))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn report() -> GraphExplainReport {
        GraphExplainReport {
            schema_version: "aiperf.graph.explain.v1".to_owned(),
            input: GraphExplainInputReport {
                source: "/tmp/canonical.graph".to_owned(),
                format: "dag_jsonl".to_owned(),
                root_count: 0,
                node_count: 0,
                segment_count: 0,
                adapter_warnings: Vec::new(),
                bundle_findings: Vec::new(),
            },
            programs: Vec::new(),
        }
    }

    #[test]
    fn persistent_output_failure_is_a_typed_graph_error() {
        let mut writer = FailingWriter;
        let error = emit_report(&report(), TextJsonFormat::Json, &mut writer)
            .expect_err("writer must reject final explanation output");
        assert_eq!(error.code.as_str(), "output-write-failed");
        assert_eq!(error.source.as_deref(), Some("/tmp/canonical.graph"));
    }

    /// An authored node id that carries a terminal escape, a BEL, and a newline
    /// followed by a line that looks like a validation verdict. Graph node ids
    /// are arbitrary strings, so every one of these bytes is authorable.
    const UNSAFE_NODE_ID: &str = "node\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";

    /// The same payload in an authored trace id. Node IDs can also reach the
    /// validate renderer through finding locations and context values.
    const UNSAFE_TRACE_ID: &str = "trace\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";

    fn unsafe_id_bundle(trace_id: &str, node_id: &str) -> GraphInputBundle {
        let graph: GraphRecord = serde_json::from_value(serde_json::json!({
            "state": {"out": {}},
            "nodes": {node_id: {"output": "out"}},
            "edges": [{"source": "START", "target": node_id}],
        }))
        .expect("the authored unsafe-id graph decodes");
        GraphInputBundle {
            metadata: GraphInputMetadata {
                format: "test".to_owned(),
                root_count: 1,
                node_count: 1,
                warning_facts: Vec::new(),
            },
            programs: vec![GraphTraceProgram {
                report_session_num: None,
                request_identity: None,
                profiling: GraphTracePlan {
                    graph,
                    trace: TraceRecord {
                        id: trace_id.to_owned(),
                        graph_ref: None,
                        initial_state: BTreeMap::new(),
                    },
                    arrival_offset_ns: None,
                },
                warmup: None,
                environment: None,
                replay: None,
                driver: TraceDriverSpec::static_graph(),
            }],
            segments: Arc::new(LayeredSegmentStore::default()),
            concurrent_windows: None,
        }
    }

    /// The `explain` text report is line-oriented: an authored node id must not
    /// be able to forge one of its lines or drive the reader's terminal, while
    /// the JSON report keeps the exact authored value for machine consumers.
    #[test]
    fn the_explain_text_report_neutralizes_an_authored_identifier() {
        let inspection = inspect_bundle(
            &unsafe_id_bundle("trace", UNSAFE_NODE_ID),
            GraphInspectionOptions::default(),
        );
        let report =
            GraphExplainReport::from_inspection("/tmp/unsafe.graph".to_owned(), inspection);

        let mut text = Vec::new();
        emit_report(&report, TextJsonFormat::Text, &mut text).expect("the text report renders");
        let text = String::from_utf8(text).expect("the text report is UTF-8");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the console: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the console: {text:?}"
        );
        assert_eq!(
            text.lines()
                .filter(|line| line.starts_with("OK: 0 errors"))
                .count(),
            0,
            "an authored newline forged a report line: {text:?}"
        );
        assert!(
            text.lines().any(|line| line.contains("node\u{FFFD}[2J")),
            "the node line still names the node, with the hazard replaced: {text:?}"
        );

        // The JSON report is the machine contract: it carries the authored id
        // unchanged, and `serde_json` escapes the bytes itself.
        let mut json = Vec::new();
        emit_report(&report, TextJsonFormat::Json, &mut json).expect("the JSON report renders");
        let parsed: serde_json::Value =
            serde_json::from_slice(&json).expect("the JSON report parses");
        assert_eq!(
            parsed["programs"][0]["profiling"]["topology"]["nodes"][0]["id"],
            serde_json::Value::String(UNSAFE_NODE_ID.to_owned()),
            "the JSON report must keep the authored identifier byte for byte"
        );
    }

    #[test]
    fn validate_sanitizes_populated_undeclared_channel_location_and_context() {
        let mut bundle = unsafe_id_bundle("trace", UNSAFE_NODE_ID);
        bundle.programs[0].profiling.graph = serde_json::from_value(serde_json::json!({
            "state": {"out": {}},
            "nodes": {UNSAFE_NODE_ID: {
                "output": "out", "inputs": [{"channel": UNSAFE_TRACE_ID, "count": 1}]
            }},
            "edges": [{"source": "START", "target": UNSAFE_NODE_ID}],
        }))
        .unwrap();
        let report = GraphValidateReport::from_inspection(
            "/tmp/unsafe.graph".to_owned(),
            inspect_bundle(&bundle, GraphInspectionOptions::default()),
        );
        let issue = report
            .issues
            .iter()
            .find(|issue| issue.code == "channel-read-undeclared")
            .expect("undeclared read is retained for inspection");
        assert!(issue.location.as_ref().unwrap().contains(UNSAFE_NODE_ID));
        assert_eq!(issue.context["node_id"], UNSAFE_NODE_ID);
        assert_eq!(issue.context["channel"], UNSAFE_TRACE_ID);
        let mut text = Vec::new();
        emit_validate_report(&report, TextJsonFormat::Text, &mut text).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert!(!text.contains('\u{1b}'), "{text:?}");
        assert!(!text.contains('\u{7}'), "{text:?}");
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "{text:?}"
        );
        assert!(text.contains("graph.nodes.node\u{fffd}"), "{text:?}");
        assert!(text.contains("channel=trace\u{fffd}"), "{text:?}");
    }

    #[test]
    fn explain_sanitizes_each_authored_topology_and_readiness_field() {
        use crate::graph::report::{GraphNodeInputReport, ReadinessUnavailableReport};
        let mut report = GraphExplainReport::from_inspection(
            "/tmp/unsafe.graph".to_owned(),
            inspect_bundle(
                &unsafe_id_bundle("trace", "node"),
                GraphInspectionOptions::default(),
            ),
        );
        let plan = &mut report.programs[0].profiling;
        let node = &mut plan.topology.nodes[0];
        node.inputs = vec![GraphNodeInputReport {
            channel: UNSAFE_NODE_ID.to_owned(),
            count: "all".to_owned(),
        }];
        node.prompt_splice_channels = vec![UNSAFE_NODE_ID.to_owned()];
        node.model_override = Some(UNSAFE_NODE_ID.to_owned());
        plan.topology.channels[0].name = UNSAFE_NODE_ID.to_owned();
        plan.readiness_waves.as_mut().unwrap()[0].trigger = UNSAFE_NODE_ID.to_owned();
        let mut text = Vec::new();
        emit_report(&report, TextJsonFormat::Text, &mut text).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert!(!text.contains('\u{1b}'), "{text:?}");
        assert!(!text.contains('\u{7}'), "{text:?}");
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "{text:?}"
        );
        let plan = &mut report.programs[0].profiling;
        plan.readiness_waves = None;
        plan.readiness_unavailable = Some(ReadinessUnavailableReport {
            code: UNSAFE_NODE_ID.to_owned(),
            message: UNSAFE_TRACE_ID.to_owned(),
        });
        let mut text = Vec::new();
        emit_report(&report, TextJsonFormat::Text, &mut text).unwrap();
        let text = String::from_utf8(text).unwrap();
        assert!(!text.contains('\u{1b}'), "{text:?}");
        assert!(!text.contains('\u{7}'), "{text:?}");
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "{text:?}"
        );
    }

    /// The `validate` text report renders the issue's trace id, `location` and
    /// context values from authored identifiers, so it needs the same
    /// neutralization.
    #[test]
    fn the_validate_text_report_neutralizes_an_authored_identifier() {
        let inspection = inspect_bundle(
            &unsafe_id_bundle(UNSAFE_TRACE_ID, "node"),
            GraphInspectionOptions {
                requires_arrival_offsets: true,
            },
        );
        let report =
            GraphValidateReport::from_inspection("/tmp/unsafe.graph".to_owned(), inspection);
        assert_eq!(
            report.summary.errors, 1,
            "the missing arrival offset must produce exactly one issue: {report:?}"
        );

        let mut text = Vec::new();
        emit_validate_report(&report, TextJsonFormat::Text, &mut text)
            .expect("the text report renders");
        let text = String::from_utf8(text).expect("the text report is UTF-8");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the console: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the console: {text:?}"
        );
        assert_eq!(
            text.lines().filter(|line| line.starts_with("OK:")).count(),
            0,
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.lines()
                .any(|line| line.starts_with("FAIL: 1 error(s)")),
            "the report's own verdict is still the only one: {text:?}"
        );
        assert!(
            text.lines()
                .any(|line| line.contains("arrival-offset-missing")),
            "the finding is still reported: {text:?}"
        );
    }
}
