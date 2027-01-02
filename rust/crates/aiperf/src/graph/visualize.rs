// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Native graph visualization presentation boundary.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::{self, Write};
use std::path::Path;

use aiperf_core::model::graph::model::{END_NODE_ID, START_NODE_ID};
use aiperf_workloads::graph::inspect::{
    GraphBundleInspection, GraphEdgeScheduleAnchor, GraphInspectionOptions,
    GraphInspectionSeverity, GraphProgramInspection, GraphTopologyInspection, ReadinessInspection,
    inspect_bundle,
};

use super::report::{GraphCommandError, GraphCommandErrorCode};
use super::{LoadedGraphInput, VisualizeFormat, sanitize_console_field};

/// Where a rendering is going, which decides whether authored characters are
/// neutralized.
///
/// Both sinks escape the Mermaid and Markdown syntax identically. Only
/// [`RenderingSink::Terminal`] additionally replaces control and format
/// characters with U+FFFD, because a raw ESC or OSC in an authored label
/// reaches the reader's terminal there. [`RenderingSink::File`] keeps the
/// authored bytes: an `--output` file is the artifact the user asked for, not
/// a console surface, and a zero-width or bidi character in an authored id
/// must survive there exactly as it does in the graph input.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RenderingSink {
    Terminal,
    File,
}

/// Render one selected profiling topology after the single retained load.
pub(super) fn run(
    input: LoadedGraphInput,
    requested_trace: Option<&str>,
    output_path: Option<&Path>,
    output_format: VisualizeFormat,
    no_validate: bool,
) -> Result<i32, GraphCommandError> {
    let LoadedGraphInput { source, prepared } = input;
    let inspection = inspect_bundle(&prepared.bundle, GraphInspectionOptions::default());
    let program = select_program(&inspection, requested_trace, &source)?;
    let issues = validation_errors(&inspection);
    if !no_validate && !issues.is_empty() {
        write_validation_errors(&issues)?;
        return Ok(1);
    }

    let sink = if output_path.is_some() {
        RenderingSink::File
    } else {
        RenderingSink::Terminal
    };
    let mermaid = render_mermaid(&program.profiling.topology, sink);
    let rendered = match output_format {
        VisualizeFormat::Mermaid => mermaid,
        VisualizeFormat::Markdown => render_markdown(
            source.display().to_string(),
            &inspection.format,
            program,
            &mermaid,
            sink,
        ),
    };
    match output_path {
        Some(path) => write_output_atomically(path, rendered.as_bytes())?,
        None => {
            let stdout = io::stdout();
            stdout
                .lock()
                .write_all(rendered.as_bytes())
                .map_err(|cause| {
                    GraphCommandError::with_cause(
                        GraphCommandErrorCode::OutputWriteFailed,
                        "could not write graph visualization",
                        Some(source.display().to_string()),
                        anyhow::Error::new(cause),
                    )
                })?;
        }
    }
    Ok(0)
}

/// Flush and atomically publish rendered visualization bytes beside their destination.
pub(super) fn write_output_atomically(path: &Path, bytes: &[u8]) -> Result<(), GraphCommandError> {
    write_output_atomically_with_persist(
        path,
        bytes,
        |target| fs::symlink_metadata(target),
        |temporary, target| {
            temporary
                .persist(target)
                .map(|_| ())
                .map_err(|error| error.error)
        },
    )
}

fn write_output_atomically_with_persist<M, P>(
    path: &Path,
    bytes: &[u8],
    symlink_metadata: M,
    persist: P,
) -> Result<(), GraphCommandError>
where
    M: FnOnce(&Path) -> io::Result<fs::Metadata>,
    P: FnOnce(tempfile::NamedTempFile, &Path) -> io::Result<()>,
{
    // Decide the destination's parent before the target check. A
    // `symlink_metadata` on a path whose parent is a regular file fails with
    // `ENOTDIR`, which the target check reports as a bare errno with no path;
    // the same errno also describes a regular file target, so the reader cannot
    // tell which condition they hit. Checking the parent first keeps this
    // specific diagnostic reachable, and it names the parent so the report is
    // actionable in text mode, where the error's `source` field is not printed.
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_metadata = fs::metadata(parent).map_err(|cause| output_write_error(path, cause))?;
    if !parent_metadata.is_dir() {
        return Err(output_write_error(
            path,
            io::Error::new(
                io::ErrorKind::NotADirectory,
                format!("output parent is not a directory: {}", parent.display()),
            ),
        ));
    }

    check_output_target(path, symlink_metadata)?;

    let mut temporary =
        tempfile::NamedTempFile::new_in(parent).map_err(|cause| output_write_error(path, cause))?;
    temporary
        .write_all(bytes)
        .map_err(|cause| output_write_error(path, cause))?;
    temporary
        .flush()
        .map_err(|cause| output_write_error(path, cause))?;
    temporary
        .as_file()
        .sync_all()
        .map_err(|cause| output_write_error(path, cause))?;
    persist(temporary, path).map_err(|cause| output_write_error(path, cause))?;
    Ok(())
}

fn check_output_target<F>(path: &Path, symlink_metadata: F) -> Result<(), GraphCommandError>
where
    F: FnOnce(&Path) -> io::Result<fs::Metadata>,
{
    match symlink_metadata(path) {
        Ok(metadata) => {
            if !metadata.file_type().is_file() {
                return Err(output_invalid_error(
                    path,
                    "graph visualization output must be a regular file path",
                ));
            }
            #[cfg(unix)]
            {
                Ok(())
            }
            #[cfg(not(unix))]
            {
                Err(output_invalid_error(
                    path,
                    "existing graph visualization output cannot be replaced atomically on this platform",
                ))
            }
        }
        Err(cause) if cause.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(cause) => Err(output_write_error(path, cause)),
    }
}

fn output_invalid_error(path: &Path, message: &'static str) -> GraphCommandError {
    GraphCommandError::new(
        GraphCommandErrorCode::OutputInvalid,
        format!("[output-invalid] {message}"),
        Some(path.display().to_string()),
    )
}

fn output_write_error(path: &Path, cause: impl Into<anyhow::Error>) -> GraphCommandError {
    let cause: anyhow::Error = cause.into();
    GraphCommandError::with_cause(
        GraphCommandErrorCode::OutputWriteFailed,
        "[output-write-failed] could not write graph visualization output",
        Some(path.display().to_string()),
        cause.context(format!(
            "writing graph visualization output {}",
            path.display()
        )),
    )
}

fn select_program<'a>(
    inspection: &'a GraphBundleInspection,
    requested_trace: Option<&str>,
    source: &std::path::Path,
) -> Result<&'a GraphProgramInspection, GraphCommandError> {
    let program = match requested_trace {
        Some(trace_id) => inspection
            .programs
            .iter()
            .find(|program| program.trace_id == trace_id),
        None => inspection.programs.first(),
    };
    program.ok_or_else(|| {
        let available = inspection
            .programs
            .iter()
            .map(|program| program.trace_id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        let detail = if requested_trace.is_some() {
            format!("[trace-not-found] trace was not found; available traces: {available}")
        } else {
            "[bundle-empty] graph input contains no programs".to_owned()
        };
        GraphCommandError::new(
            if requested_trace.is_some() {
                GraphCommandErrorCode::TraceNotFound
            } else {
                GraphCommandErrorCode::InputLoweringFailed
            },
            detail,
            Some(source.display().to_string()),
        )
    })
}

fn validation_errors(
    inspection: &GraphBundleInspection,
) -> Vec<&aiperf_workloads::graph::inspect::GraphInspectionIssue> {
    inspection
        .issues
        .iter()
        .chain(inspection.programs.iter().flat_map(|program| {
            program.profiling.issues.iter().chain(
                program
                    .warmup
                    .iter()
                    .flat_map(|warmup| warmup.issues.iter()),
            )
        }))
        .filter(|issue| issue.severity == GraphInspectionSeverity::Error)
        .collect()
}

fn write_validation_errors(
    issues: &[&aiperf_workloads::graph::inspect::GraphInspectionIssue],
) -> Result<(), GraphCommandError> {
    let stderr = io::stderr();
    let mut output = stderr.lock();
    write_validation_errors_to(issues, &mut output)
}

fn write_validation_errors_to<W: Write>(
    issues: &[&aiperf_workloads::graph::inspect::GraphInspectionIssue],
    output: &mut W,
) -> Result<(), GraphCommandError> {
    for issue in issues {
        writeln!(
            output,
            "ERROR [{}]: {}",
            sanitize_console_field(&issue.code),
            sanitize_console_field(&issue.message)
        )
        .map_err(|cause| {
            GraphCommandError::with_cause(
                GraphCommandErrorCode::OutputWriteFailed,
                "could not write graph visualization diagnostics",
                None,
                anyhow::Error::new(cause),
            )
        })?;
    }
    writeln!(
        output,
        "rerun with --no-validate to render best-effort topology"
    )
    .map_err(|cause| {
        GraphCommandError::with_cause(
            GraphCommandErrorCode::OutputWriteFailed,
            "could not write graph visualization diagnostics",
            None,
            anyhow::Error::new(cause),
        )
    })
}

/// Render one normalized resolved graph topology as Mermaid source.
pub(super) fn render_mermaid(topology: &GraphTopologyInspection, sink: RenderingSink) -> String {
    let node_ids = topology
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.id.as_str(), format!("n{index}")))
        .collect::<BTreeMap<_, _>>();
    let mut unknown_ids = BTreeMap::new();
    for edge in &topology.edges {
        for endpoint in [&edge.source, &edge.target] {
            if endpoint != START_NODE_ID
                && endpoint != END_NODE_ID
                && !node_ids.contains_key(endpoint.as_str())
            {
                let next = unknown_ids.len();
                unknown_ids
                    .entry(endpoint.as_str())
                    .or_insert_with(|| format!("u{next}"));
            }
        }
    }

    let mut text = "flowchart LR\n  start([\"START\"])\n".to_owned();
    for (index, node) in topology.nodes.iter().enumerate() {
        let identifier = format!("n{index}");
        let class = match node.kind {
            aiperf_workloads::graph::inspect::GraphNodeKind::Llm => "llm",
            aiperf_workloads::graph::inspect::GraphNodeKind::Tool => "tool",
            aiperf_workloads::graph::inspect::GraphNodeKind::NoRequest => "no_request",
        };
        let mut label = escape_label(&node.id, sink);
        if let Some(delay) = node.min_start_delay_us {
            let _ = write!(label, "<br/>min-start +{delay}us");
        }
        let _ = writeln!(text, "  {identifier}[\"{label}\"]:::{class}");
    }
    for (node_id, identifier) in &unknown_ids {
        let _ = writeln!(
            text,
            "  {identifier}[\"{}\"]:::invalid",
            escape_label(node_id, sink)
        );
    }
    text.push_str("  end_node([\"END\"])\n");

    for edge in &topology.edges {
        let Some(source) = endpoint_identifier(&edge.source, &node_ids, &unknown_ids) else {
            continue;
        };
        let Some(target) = endpoint_identifier(&edge.target, &node_ids, &unknown_ids) else {
            continue;
        };
        let _ = writeln!(text, "  {source} -->|\"{}\"| {target}", edge_label(edge));
    }
    for node in topology.nodes.iter() {
        let has_explicit_successor = topology.edges.iter().any(|edge| {
            edge.source == node.id
                && (edge.target == END_NODE_ID || node_ids.contains_key(edge.target.as_str()))
        });
        if !has_explicit_successor && let Some(identifier) = node_ids.get(node.id.as_str()) {
            let _ = writeln!(text, "  {identifier} -. implicit .-> end_node");
        }
    }
    text.push_str("  classDef llm fill:#76b900,color:#000,stroke:#333\n");
    text.push_str("  classDef tool fill:#5b8def,color:#fff,stroke:#333\n");
    if topology
        .nodes
        .iter()
        .any(|node| node.kind == aiperf_workloads::graph::inspect::GraphNodeKind::NoRequest)
    {
        text.push_str("  classDef no_request fill:#E9F0FF,color:#183153,stroke:#3468D4\n");
    }
    text.push_str("  classDef invalid fill:#d9534f,color:#fff,stroke:#333\n");
    text
}

fn endpoint_identifier<'a>(
    endpoint: &'a str,
    node_ids: &'a BTreeMap<&str, String>,
    unknown_ids: &'a BTreeMap<&str, String>,
) -> Option<&'a str> {
    match endpoint {
        START_NODE_ID => Some("start"),
        END_NODE_ID => Some("end_node"),
        _ => node_ids
            .get(endpoint)
            .or_else(|| unknown_ids.get(endpoint))
            .map(String::as_str),
    }
}

fn edge_label(edge: &aiperf_workloads::graph::inspect::GraphEdgeInspection) -> String {
    let schedule = match edge.schedule_anchor {
        GraphEdgeScheduleAnchor::Completion => "completion",
        GraphEdgeScheduleAnchor::Dispatch => "dispatch",
    };
    let mut fragments = vec![format!("schedule {schedule}")];
    for (name, value) in [
        ("completion", edge.completion_delay_us),
        ("dispatch", edge.dispatch_delay_us),
        ("first-token", edge.first_token_delay_us),
        ("min-start", edge.min_start_delay_us),
    ] {
        if let Some(value) = value {
            fragments.push(format!("{name} +{value}us"));
        }
    }
    fragments.join(", ")
}

/// Escape one authored label for a Mermaid node.
///
/// Mermaid syntax is escaped first (quotes, angle brackets, ampersands) and the
/// authored newline becomes the renderer's `<br/>`. For
/// [`RenderingSink::Terminal`] every remaining control, format and separator
/// character is then replaced with U+FFFD: a node id is an arbitrary authored
/// string, and a raw ESC or OSC in a label reaches the reader's terminal when
/// the rendering goes to stdout. [`RenderingSink::File`] stops after the syntax
/// escaping, so an authored Cf character survives byte-exactly in the file.
fn escape_label(text: &str, sink: RenderingSink) -> String {
    let escaped = text
        .replace('&', "&amp;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace("\r\n", "<br/>")
        .replace(['\r', '\n'], "<br/>");
    match sink {
        RenderingSink::Terminal => sanitize_console_field(&escaped),
        RenderingSink::File => escaped,
    }
}

fn render_markdown(
    source: String,
    format: &str,
    program: &GraphProgramInspection,
    mermaid: &str,
    sink: RenderingSink,
) -> String {
    let mut text = format!(
        "## Graph topology\n\n```mermaid\n{mermaid}```\n\nThis is the selected trace's resolved graph topology.\n\n## Resolved plan\n\n- Source: {}\n- Format: {}\n- Trace: {}\n- Driver: {}\n\n## Illustrative readiness waves\n\n",
        escape_markdown(&source, sink),
        escape_markdown(format, sink),
        escape_markdown(&program.trace_id, sink),
        escape_markdown(&program.driver, sink),
    );
    match &program.profiling.readiness {
        ReadinessInspection::Available { waves } => {
            text.push_str("| Wave | Nodes ready | Trigger |\n|---:|---|---|\n");
            for wave in waves {
                let _ = writeln!(
                    text,
                    "| {} | {} | {} |",
                    wave.wave,
                    wave.node_ids
                        .iter()
                        .map(|node_id| escape_markdown(node_id, sink))
                        .collect::<Vec<_>>()
                        .join(", "),
                    escape_markdown(&normalize_readiness_trigger(&wave.trigger), sink)
                );
            }
        }
        ReadinessInspection::Unavailable { code, message } => {
            let _ = writeln!(
                text,
                "Unavailable [{}]: {}.",
                escape_markdown(code, sink),
                escape_markdown(message, sink)
            );
        }
    }
    text
}

fn normalize_readiness_trigger(trigger: &str) -> String {
    trigger
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>()
        .join(", ")
}

/// Escape one authored value for a Markdown table cell or list item.
///
/// Markdown syntax is escaped first, and the authored newline becomes `<br/>`.
/// For [`RenderingSink::Terminal`] every remaining control, format and
/// separator character is then replaced with U+FFFD for the same reason as
/// [`escape_label`]: the rendering can go to stdout, and an authored escape
/// sequence must not reach the reader's terminal. [`RenderingSink::File`] stops
/// after the syntax escaping, so an authored Cf character survives byte-exactly
/// in the file.
fn escape_markdown(text: &str, sink: RenderingSink) -> String {
    let escaped = text
        .replace('\\', "\\\\")
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('|', "\\|")
        .replace('!', "\\!")
        .replace('[', "\\[")
        .replace(']', "\\]")
        .replace('(', "\\(")
        .replace(')', "\\)")
        .replace("\r\n", "<br/>")
        .replace(['\r', '\n'], "<br/>");
    match sink {
        RenderingSink::Terminal => sanitize_console_field(&escaped),
        RenderingSink::File => escaped,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::io;
    use std::path::Path;
    use std::sync::Arc;

    use aiperf_core::model::graph::driver::TraceDriverSpec;
    use aiperf_core::model::graph::input::{GraphInputBundle, GraphInputMetadata};
    use aiperf_core::model::graph::model::{
        GraphRecord, GraphTracePlan, GraphTraceProgram, TraceRecord,
    };
    use aiperf_core::segment_store::layered::LayeredSegmentStore;
    use aiperf_workloads::graph::inspect::{GraphInspectionOptions, inspect_bundle};

    use super::{
        GraphCommandErrorCode, RenderingSink, check_output_target, render_markdown, render_mermaid,
        select_program, validation_errors, write_output_atomically_with_persist,
    };
    // The only use in this module sits inside a Unix-only test, so the import
    // is gated the same way: an unconditional `use` is unused code on Windows.
    #[cfg(unix)]
    use super::write_output_atomically;

    fn graph(json: &str) -> GraphRecord {
        serde_json::from_str(json).expect("parse test graph")
    }

    fn program(id: &str, graph: GraphRecord) -> GraphTraceProgram {
        GraphTraceProgram {
            report_session_num: None,
            request_identity: None,
            profiling: GraphTracePlan {
                graph,
                trace: TraceRecord {
                    id: id.to_owned(),
                    graph_ref: None,
                    initial_state: BTreeMap::new(),
                },
                arrival_offset_ns: None,
            },
            warmup: None,
            environment: None,
            replay: None,
            driver: TraceDriverSpec::static_graph(),
        }
    }

    fn bundle(programs: Vec<GraphTraceProgram>) -> GraphInputBundle {
        GraphInputBundle {
            metadata: GraphInputMetadata {
                format: "test".to_owned(),
                root_count: programs.len(),
                node_count: programs
                    .iter()
                    .map(|program| program.profiling.graph.llm_node_count())
                    .sum(),
                warning_facts: Vec::new(),
            },
            programs,
            segments: Arc::new(LayeredSegmentStore::default()),
            concurrent_windows: None,
        }
    }

    fn mixed_anchor_graph() -> GraphRecord {
        graph(
            r#"{
                "state": {"a_out": {}, "b_out": {}, "c_out": {}},
                "nodes": {
                    "a": {"output": "a_out"},
                    "b": {"output": "b_out"},
                    "c": {"output": "c_out"}
                },
                "edges": [
                    {"source": "START", "target": "a"},
                    {"source": "START", "target": "b"},
                    {"source": "a", "target": "c"},
                    {"source": "b", "target": "c", "delay_after_predecessor_start_us": 0}
                ]
            }"#,
        )
    }

    #[test]
    fn validation_diagnostic_fields_are_sanitized_at_the_writer() {
        let issue = aiperf_workloads::graph::inspect::GraphInspectionIssue {
            code: "code\u{1b}\nforged".to_owned(),
            severity: aiperf_workloads::graph::inspect::GraphInspectionSeverity::Error,
            trace_id: None,
            phase: None,
            location: None,
            message: "message\u{7}\u{2028}forged".to_owned(),
            context: BTreeMap::new(),
        };
        let mut bytes = Vec::new();
        super::write_validation_errors_to(&[&issue], &mut bytes).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert_eq!(
            text,
            "ERROR [code\u{fffd}\u{fffd}forged]: message\u{fffd}\u{fffd}forged\nrerun with --no-validate to render best-effort topology\n"
        );
    }

    #[test]
    fn validation_gate_accepts_mixed_anchor_fan_in_in_every_retained_plan() {
        let mut warmup = program(
            "warmup",
            graph(
                r#"{"state":{"out":{}},"nodes":{"n":{"output":"out"}},"edges":[{"source":"START","target":"n"}]}"#,
            ),
        );
        warmup.warmup = Some(GraphTracePlan {
            graph: mixed_anchor_graph(),
            trace: TraceRecord {
                id: "warmup-plan".to_owned(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        });
        let inspection = inspect_bundle(
            &bundle(vec![
                program("selected", mixed_anchor_graph()),
                program("unselected", mixed_anchor_graph()),
                warmup,
            ]),
            GraphInspectionOptions::default(),
        );
        let errors = validation_errors(&inspection);

        assert_eq!(inspection.programs.len(), 3);
        assert!(inspection.programs[2].warmup.is_some());
        assert!(errors.is_empty(), "{errors:?}");
    }

    #[test]
    fn validation_gate_forwards_selected_unselected_and_warmup_errors() {
        let invalid_graph = || {
            graph(
                r#"{"state":{"out":{}},"nodes":{"n":{"output":"out"}},"edges":[{"source":"START","target":"n"},{"source":"n","target":"END"},{"source":"n","target":"missing"}]}"#,
            )
        };
        let mut warmup = program(
            "warmup",
            graph(
                r#"{"state":{"out":{}},"nodes":{"n":{"output":"out"}},"edges":[{"source":"START","target":"n"},{"source":"n","target":"END"}]}"#,
            ),
        );
        warmup.warmup = Some(GraphTracePlan {
            graph: invalid_graph(),
            trace: TraceRecord {
                id: "warmup-plan".to_owned(),
                graph_ref: None,
                initial_state: BTreeMap::new(),
            },
            arrival_offset_ns: None,
        });
        let inspection = inspect_bundle(
            &bundle(vec![
                program("selected", invalid_graph()),
                program("unselected", invalid_graph()),
                warmup,
            ]),
            GraphInspectionOptions::default(),
        );
        let errors = validation_errors(&inspection);

        assert_eq!(errors.len(), 3);
        assert_eq!(errors[0].trace_id.as_deref(), Some("selected"));
        assert_eq!(errors[1].trace_id.as_deref(), Some("unselected"));
        assert_eq!(errors[2].trace_id.as_deref(), Some("warmup"));
        assert!(matches!(
            errors[2].phase,
            Some(aiperf_workloads::graph::inspect::GraphPlanPhase::Warmup)
        ));
    }

    #[test]
    fn metadata_failure_is_an_output_write_failure() {
        let error = check_output_target(Path::new("/tmp/graph.mmd"), |_| {
            Err(io::Error::from(io::ErrorKind::PermissionDenied))
        })
        .expect_err("metadata failure must reject the output");

        assert!(matches!(
            error.code,
            GraphCommandErrorCode::OutputWriteFailed
        ));
        assert!(error.message.contains("output-write-failed"));
    }

    #[test]
    fn non_directory_parent_is_named_in_the_refusal() {
        // A destination whose parent is a regular file is refused by the
        // filesystem with `ENOTDIR` — the same errno a regular-file *target*
        // produces. The refusal must therefore name the parent, or the reader
        // cannot tell which of the two conditions they hit.
        let directory = tempfile::tempdir().expect("create output directory");
        let blocker = directory.path().join("not-a-directory");
        fs::write(&blocker, b"regular file").expect("create blocking file");
        let destination = blocker.join("graph.mmd");

        let error = write_output_atomically_with_persist(
            &destination,
            b"rendered graph",
            |target| fs::symlink_metadata(target),
            |_temporary, _target| panic!("no temporary file may be persisted"),
        )
        .expect_err("a non-directory parent must reject the output");

        assert!(matches!(
            error.code,
            GraphCommandErrorCode::OutputWriteFailed
        ));
        use std::error::Error as _;
        let reasons: Vec<String> = std::iter::successors(error.source(), |cause| (*cause).source())
            .map(ToString::to_string)
            .collect();
        let detail = reasons.join(": ");
        assert!(
            detail.contains("output parent is not a directory"),
            "the refusal must name the parent condition, got: {detail}"
        );
        assert!(
            detail.contains(&blocker.display().to_string()),
            "the refusal must name the offending parent path, got: {detail}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn ancestor_and_trailing_separator_failures_name_the_destination() {
        use std::error::Error as _;

        let directory = tempfile::tempdir().expect("output directory");
        let blocker = directory.path().join("blocker");
        fs::write(&blocker, b"keep this file").expect("blocking file");
        let trailing = std::path::PathBuf::from(format!("{}/", blocker.display()));
        for destination in [blocker.join("sub/graph.mmd"), trailing] {
            let error = write_output_atomically(&destination, b"graph")
                .expect_err("non-directory components must refuse publication");
            assert!(matches!(
                error.code,
                GraphCommandErrorCode::OutputWriteFailed
            ));
            let reasons: Vec<String> =
                std::iter::successors(error.source(), |cause| (*cause).source())
                    .map(ToString::to_string)
                    .collect();
            assert!(
                reasons
                    .join(": ")
                    .contains(&destination.display().to_string()),
                "console cause must identify the output: {reasons:?}"
            );
        }
        assert_eq!(fs::read(&blocker).unwrap(), b"keep this file");
        assert_eq!(fs::read_dir(directory.path()).unwrap().count(), 1);
    }

    #[test]
    fn persist_failure_cleans_up_the_temporary_file() {
        let directory = tempfile::tempdir().expect("create output directory");
        let destination = directory.path().join("graph.mmd");
        let error = write_output_atomically_with_persist(
            &destination,
            b"rendered graph",
            |target| fs::symlink_metadata(target),
            |temporary, target| {
                fs::create_dir(target)?;
                temporary
                    .persist(target)
                    .map(|_| ())
                    .map_err(|error| error.error)
            },
        )
        .expect_err("persist failure must reject the output");

        assert!(matches!(
            error.code,
            GraphCommandErrorCode::OutputWriteFailed
        ));
        assert!(error.message.contains("output-write-failed"));
        let entries = fs::read_dir(directory.path())
            .expect("read output directory")
            .collect::<Result<Vec<_>, _>>()
            .expect("read output directory entries");
        assert_eq!(entries.len(), 1);
        assert!(entries[0].path().is_dir());
    }

    /// `graph visualize --trace <missing>` lists the available trace ids in its
    /// `[trace-not-found]` message, and those ids are authored graph content.
    /// The console rendering must not let one forge a line (a newline) or drive
    /// the reader's terminal (an ESC/BEL), while the JSON envelope keeps the
    /// authored value exact for machine consumers.
    #[test]
    fn a_trace_not_found_error_neutralizes_an_authored_trace_id() {
        const AUTHORED: &str = "trace\u{1b}[2J\u{1b}]0;pwned\u{7}\nOK: 0 errors, 0 warning(s).";
        let inspection = inspect_bundle(
            &bundle(vec![program(
                AUTHORED,
                graph(
                    r#"{"state":{"out":{}},"nodes":{"n":{"output":"out"}},"edges":[{"source":"START","target":"n"}]}"#,
                ),
            )]),
            GraphInspectionOptions::default(),
        );
        let error = select_program(
            &inspection,
            Some("no-such-trace"),
            Path::new("/tmp/graph.conditional.yaml"),
        )
        .expect_err("a missing trace must be refused");

        let mut console = Vec::new();
        crate::graph::write_error_to(
            crate::graph::report::GraphOperation::Visualize,
            &error,
            false,
            &mut console,
        )
        .expect("the console report writes");
        let text = String::from_utf8(console).expect("console output is UTF-8");

        assert!(
            !text.contains('\u{1b}'),
            "an authored escape sequence reached the console: {text:?}"
        );
        assert!(
            !text.contains('\u{7}'),
            "an authored BEL reached the console: {text:?}"
        );
        assert!(
            !text.lines().any(|line| line.starts_with("OK:")),
            "an authored newline forged a verdict line: {text:?}"
        );
        assert!(
            text.contains("trace\u{FFFD}[2J"),
            "the authored id must still be named with the hazard replaced: {text:?}"
        );

        let envelope =
            serde_json::to_value(error.report(crate::graph::report::GraphOperation::Visualize))
                .expect("the error envelope serializes");
        assert!(
            envelope["message"]
                .as_str()
                .is_some_and(|message| message.contains("trace\u{1b}[2J")),
            "the JSON envelope must keep the authored id exact: {envelope}"
        );
    }

    /// A rendered visualization can go to stdout, so an authored node id must
    /// not carry a terminal escape sequence into the Mermaid label or the
    /// Markdown table cell. The authored newline still becomes `<br/>`: that is
    /// the renderer's own syntax, not a line break.
    #[test]
    fn the_rendered_visualization_neutralizes_an_authored_identifier() {
        const UNSAFE: &str = "node\u{1b}[2J\u{1b}]0;pwned\u{7}\ntail";
        let graph: GraphRecord = serde_json::from_value(serde_json::json!({
            "state": {"out": {}},
            "nodes": {UNSAFE: {"output": "out"}},
            "edges": [{"source": "START", "target": UNSAFE}],
        }))
        .expect("the authored unsafe-id graph decodes");
        let inspection = inspect_bundle(
            &bundle(vec![program("trace", graph)]),
            GraphInspectionOptions::default(),
        );
        let plan = &inspection.programs[0].profiling;

        let mermaid = render_mermaid(&plan.topology, RenderingSink::Terminal);
        assert!(
            !mermaid.contains('\u{1b}'),
            "an authored escape sequence reached the Mermaid label: {mermaid:?}"
        );
        assert!(
            !mermaid.contains('\u{7}'),
            "an authored BEL reached the Mermaid label: {mermaid:?}"
        );
        assert!(
            mermaid.contains("node\u{FFFD}[2J\u{FFFD}]0;pwned\u{FFFD}<br/>tail"),
            "the label keeps the id, with the hazard replaced: {mermaid:?}"
        );

        let markdown = render_markdown(
            "/tmp/unsafe.graph".to_owned(),
            "test",
            &inspection.programs[0],
            &mermaid,
            RenderingSink::Terminal,
        );
        assert!(
            !markdown.contains('\u{1b}'),
            "an authored escape sequence reached the Markdown report: {markdown:?}"
        );
        assert!(
            !markdown.contains('\u{7}'),
            "an authored BEL reached the Markdown report: {markdown:?}"
        );
    }

    /// The `--output` file is the artifact the user asked for, not a console
    /// surface: an authored format character survives there byte-exactly, while
    /// the same rendering bound for a terminal replaces it.
    #[test]
    fn the_output_file_keeps_an_authored_format_character_that_stdout_replaces() {
        const UNSAFE: &str = "node\u{200c}\u{00ad}id";
        let graph: GraphRecord = serde_json::from_value(serde_json::json!({
            "state": {"out": {}},
            "nodes": {UNSAFE: {"output": "out"}},
            "edges": [{"source": "START", "target": UNSAFE}],
        }))
        .expect("the authored format-bearing graph decodes");
        let inspection = inspect_bundle(
            &bundle(vec![program("trace", graph)]),
            GraphInspectionOptions::default(),
        );
        let plan = &inspection.programs[0].profiling;

        let file = render_mermaid(&plan.topology, RenderingSink::File);
        assert!(
            file.contains("node\u{200c}\u{00ad}id"),
            "the file must keep the authored bytes: {file:?}"
        );
        assert!(
            !file.contains('\u{FFFD}'),
            "the file must not carry a replacement character: {file:?}"
        );

        let terminal = render_mermaid(&plan.topology, RenderingSink::Terminal);
        assert!(
            terminal.contains("node\u{FFFD}\u{FFFD}id"),
            "the terminal rendering must replace the hazards: {terminal:?}"
        );

        let markdown_file = render_markdown(
            "/tmp/format.graph".to_owned(),
            "test",
            &inspection.programs[0],
            &file,
            RenderingSink::File,
        );
        assert!(
            markdown_file.contains("node\u{200c}\u{00ad}id"),
            "the Markdown file must keep the authored bytes: {markdown_file:?}"
        );
    }
}
