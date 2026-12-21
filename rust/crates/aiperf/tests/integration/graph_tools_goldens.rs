// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process contracts for the human-readable `graph` inspection output.
//!
//! The `graph validate`, `graph explain` and `graph visualize` text renderers
//! are a user-facing contract: a changed field order, a dropped column or an
//! unescaped authored identifier is a visible regression even when every JSON
//! schema still validates. These suites pin the exact bytes of each rendering
//! against the committed goldens under `tests/goldens/graph_tools/`, driving the
//! real binary over the committed fixtures under `tests/fixtures/graph_tools/`
//! and `tests/fixtures/dag/`.
//!
//! The goldens carry two placeholders because the rendered source path is
//! machine-specific: `$SOURCE` is the canonical fixture path the command was
//! given, and `$REPO` is the repository root the fixture lives under.

use std::path::Path;
use std::process::{Command, Output};

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

fn output(args: &[&str]) -> Output {
    Command::new(binary())
        .args(args)
        .output()
        .expect("run native aiperf binary")
}

fn stderr(output: &Output) -> String {
    String::from_utf8(output.stderr.clone()).expect("stderr is UTF-8")
}

/// The canonical path of a fixture relative to the `aiperf` crate root.
fn fixture(path: &str) -> String {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(path)
        .canonicalize()
        .expect("canonical graph fixture")
        .display()
        .to_string()
}

/// Expected Markdown projection of a machine-specific source path.
fn markdown_path(path: &str) -> String {
    path.replace('\\', "\\\\")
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
        .replace(['\r', '\n'], "<br/>")
}

#[test]
fn validate_mixed_anchor_input_is_accepted_and_matches_the_human_golden() {
    // A target with a completion-triggered and a dispatch-triggered in-edge is a
    // supported topology: the executor parks it on every in-edge event. The
    // validate renderer must accept it with no anchor issue.
    let source = fixture("tests/fixtures/graph_tools/mixed-anchor.conditional.yaml");
    let output = output(&[
        "graph",
        "validate",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("stdout UTF-8"),
        include_str!("../goldens/graph_tools/validate-mixed-anchor.txt")
    );
}

#[test]
fn explain_mixed_anchor_input_matches_the_human_golden() {
    // The admitted shape explains as a valid plan: both anchored in-edges are
    // listed with their own schedule kind and no validation issue.
    let source = fixture("tests/fixtures/graph_tools/mixed-anchor.conditional.yaml");
    let output = output(&[
        "graph",
        "explain",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("explain text UTF-8"),
        include_str!("../goldens/graph_tools/explain-mixed-anchor.txt").replace("$SOURCE", &source)
    );
}

#[test]
fn visualize_mixed_anchor_mermaid_matches_the_deterministic_golden() {
    // The full visualize command admits mixed-anchor fan-in and preserves the
    // dispatch-anchored edge in its deterministic Mermaid projection.
    let source = fixture("tests/fixtures/graph_tools/mixed-anchor.conditional.yaml");
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "mermaid",
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("Mermaid is UTF-8"),
        include_str!("../goldens/graph_tools/visualize-mixed-anchor.mmd")
    );
}

#[test]
fn validate_barrier_cycle_input_is_refused_by_name_and_matches_the_human_golden() {
    // `a` dispatch-triggers `c`, `b` completion-triggers `c`, and `b` requires
    // `c`'s output. The explicit edges are acyclic, but execution parks `c` on
    // `b`'s completion while `b` waits for `c`, so static readiness must refuse
    // it instead of reporting a graph that would hang.
    let source = fixture("tests/fixtures/graph_tools/barrier-cycle.conditional.yaml");
    let output = output(&[
        "graph",
        "validate",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);

    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("stdout UTF-8"),
        include_str!("../goldens/graph_tools/validate-barrier-cycle.txt")
    );
}

#[test]
fn explain_invalid_lowered_input_is_best_effort_and_matches_the_human_golden() {
    // The barrier cycle lowers but fails validation: explain still renders the
    // plan and lists the issue instead of refusing, and withholds readiness waves.
    let source = fixture("tests/fixtures/graph_tools/barrier-cycle.conditional.yaml");
    let output = output(&[
        "graph",
        "explain",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("explain text UTF-8"),
        include_str!("../goldens/graph_tools/explain-invalid.txt").replace("$SOURCE", &source)
    );
}

#[test]
fn explain_small_input_matches_the_human_golden() {
    let source = fixture("../../tests/fixtures/dag/small.dag.jsonl");
    let output = output(&["graph", "explain", &source, "--graph-format", "dag_jsonl"]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("explain text UTF-8"),
        include_str!("../goldens/graph_tools/explain-small.txt").replace("$SOURCE", &source)
    );
}

#[test]
fn visualize_small_mermaid_matches_the_deterministic_golden() {
    let source = fixture("../../tests/fixtures/dag/small.dag.jsonl");
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "dag_jsonl",
        "--output-format",
        "mermaid",
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    assert_eq!(
        String::from_utf8(output.stdout).expect("Mermaid is UTF-8"),
        include_str!("../goldens/graph_tools/visualize-small.mmd")
    );
}

#[test]
fn visualize_markdown_describes_the_selected_resolved_plan() {
    let source = fixture("../../tests/fixtures/dag/small.dag.jsonl");
    let output = output(&["graph", "visualize", &source, "--graph-format", "dag_jsonl"]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    let markdown = String::from_utf8(output.stdout).expect("Markdown is UTF-8");
    assert_eq!(
        markdown.replace(
            &markdown_path(&source),
            "$REPO/tests/fixtures/dag/small.dag.jsonl"
        ),
        include_str!("../goldens/graph_tools/visualize-small.md")
    );
}

#[test]
fn visualize_markdown_neutralizes_backslashes_links_and_images() {
    let source = fixture("tests/fixtures/graph_tools/markdown-link-escape.conditional.yaml");
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(stderr(&output).is_empty());
    let markdown = String::from_utf8(output.stdout).expect("Markdown is UTF-8");
    let (_, plan) = markdown
        .split_once("## Resolved plan\n")
        .expect("resolved plan");
    assert!(
        plan.contains(r"trace\\\|\[text\]\(URL\)\!\[alt\]\(URL\)&lt;trace&gt;&amp;<br/>next"),
        "{plan}"
    );
    assert!(
        plan.contains(r"ready\\\|\[text\]\(URL\)\!\[alt\]\(URL\)&lt;tag&gt;&amp;<br/>line"),
        "{plan}"
    );
    assert!(!plan.contains("[text](URL)"), "{plan}");
    assert!(!plan.contains("![alt](URL)"), "{plan}");
    assert!(!plan.contains("<tag>"), "{plan}");
}

#[test]
fn visualize_markdown_escapes_authored_ids_in_readiness_rows() {
    let source = fixture("tests/fixtures/graph_tools/unsafe-node-ids.conditional.yaml");
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let markdown = String::from_utf8(output.stdout).expect("Markdown is UTF-8");
    let (_, plan) = markdown
        .split_once("## Resolved plan\n")
        .expect("resolved plan");
    assert!(
        plan.contains(r#"first \| space " \[x\] &amp; &lt;tag&gt;<br/>line"#),
        "{plan}"
    );
    // The second node's authored id carries a CRLF. Asserting the row pins the
    // single-`<br/>` collapse: dropping `\r\n` from `escape_markdown` would emit
    // two adjacent `<br/>` elements and fail here while the LF-only row above
    // still passed.
    assert!(
        plan.contains(r#"second \[x\] " &amp; &lt;&gt;<br/>line"#),
        "{plan}"
    );
    assert!(!plan.contains("first | space"), "{plan}");
    assert!(!plan.contains("second [x]"), "{plan}");
}

/// An authored path is user data too: the rendered `- Source:` line must escape
/// it, not emit it raw. A plain checkout path carries no markdown metacharacter,
/// so the fixture is copied into a directory whose name does.
#[test]
fn visualize_markdown_escapes_a_hostile_source_path() {
    let committed = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/graph_tools/markdown-link-escape.conditional.yaml");
    let scratch = tempfile::tempdir().expect("hostile-path tempdir");
    // Characters legal in a Windows and a Unix file name, all of which
    // `escape_markdown` rewrites.
    let hostile = scratch.path().join("graphs (copy) & [x] !alt");
    std::fs::create_dir(&hostile).expect("hostile directory");
    let copied = hostile.join("markdown-link-escape.conditional.yaml");
    std::fs::copy(&committed, &copied).expect("copy the fixture under the hostile path");
    let source = copied
        .canonicalize()
        .expect("canonical hostile fixture")
        .display()
        .to_string();
    assert_ne!(
        markdown_path(&source),
        source,
        "the exercised source path must carry markdown metacharacters"
    );

    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "conditional_graph",
    ]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(stderr(&output).is_empty());
    let markdown = String::from_utf8(output.stdout).expect("Markdown is UTF-8");
    assert!(
        markdown.contains(&format!("- Source: {}\n", markdown_path(&source))),
        "{markdown}"
    );
    assert!(
        !markdown.contains(&format!("- Source: {source}\n")),
        "{markdown}"
    );
}

#[test]
fn visualize_escapes_unsafe_authored_identifiers_in_visible_labels_only() {
    let source = fixture("tests/fixtures/graph_tools/unsafe-node-ids.conditional.yaml");
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "mermaid",
    ]);

    assert_eq!(output.status.code(), Some(0));
    assert!(stderr(&output).is_empty());
    let mermaid = String::from_utf8(output.stdout).expect("Mermaid is UTF-8");
    // Escape characters that break a Mermaid label, but keep the authored
    // `|` and `[x]` literal: they are inside the quoted label, not syntax.
    assert!(mermaid.contains("n0[\"first | space &quot; [x] &amp; &lt;tag&gt;<br/>line\"]:::llm"));
    assert!(mermaid.contains("n1[\"second [x] &quot; &amp; &lt;&gt;<br/>line\"]:::llm"));
    assert!(mermaid.contains("n1 -. implicit .-> end_node"));
    assert!(!mermaid.contains("first | space \" [x] & <tag>\nline"));
    assert_eq!(
        mermaid,
        include_str!("../goldens/graph_tools/visualize-unsafe-ids.mmd")
    );
}

/// `graph visualize --output` publishes the rendering at the destination and
/// leaves stdout empty. Pins the binary-level routing of `run()` into
/// `write_output_atomically`.
#[test]
fn visualize_output_path_publishes_the_rendering_to_the_destination() {
    let source = fixture("../../tests/fixtures/dag/small.dag.jsonl");
    let directory = tempfile::tempdir().expect("output directory");
    let destination = directory.path().join("graph.mmd");
    let destination_arg = destination.display().to_string();
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "dag_jsonl",
        "--output-format",
        "mermaid",
        "--output",
        &destination_arg,
    ]);

    assert_eq!(output.status.code(), Some(0), "{}", stderr(&output));
    assert!(
        output.stdout.is_empty(),
        "the rendering goes to the file only"
    );
    assert_eq!(
        std::fs::read_to_string(&destination).expect("published rendering"),
        include_str!("../goldens/graph_tools/visualize-small.mmd")
    );
}

/// A destination whose parent is a regular file is refused through the real
/// binary, and the console line names both the destination and the offending
/// parent — the dispatcher-to-`write_error` route, not just the renderer.
#[test]
fn visualize_output_under_a_non_directory_parent_names_the_destination_on_the_console() {
    let source = fixture("../../tests/fixtures/dag/small.dag.jsonl");
    let directory = tempfile::tempdir().expect("output directory");
    let blocker = directory.path().join("not-a-directory");
    std::fs::write(&blocker, b"keep this file").expect("blocking file");
    let destination = blocker.join("graph.mmd");
    let destination_arg = destination.display().to_string();
    let output = output(&[
        "graph",
        "visualize",
        &source,
        "--graph-format",
        "dag_jsonl",
        "--output-format",
        "mermaid",
        "--output",
        &destination_arg,
    ]);

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        output.stdout.is_empty(),
        "a refused write emits no rendering"
    );
    let console = stderr(&output);
    assert!(
        console.lines().any(|line| line.contains("reason:")
            && line.contains("output parent is not a directory")
            && line.contains(&blocker.display().to_string())),
        "the reason line must name the parent condition and path: {console}"
    );
    assert_eq!(
        std::fs::read(&blocker).unwrap(),
        b"keep this file",
        "the blocking file is untouched"
    );
}
