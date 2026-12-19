// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end contract of the `generated_agent` graph-inspection output.
//!
//! These contracts live on the raw bytes the CLI writes, so they are pinned by
//! spawning the binary rather than by unit tests over the renderers:
//!
//! - `graph explain --output-format json` is the plan summary itself,
//!   byte-equal to the `plan-summary.json` that `graph export-plan` writes —
//!   the document is the oracle's own artifact, so one trailing newline of
//!   drift is a parity break;
//! - a malformed `AIPERF_GENERATED_AGENT_*` limit override is an
//!   environment-owned refusal: the JSON envelope names the variable in
//!   `details` and does not blame the profile with a decode-failure code;
//! - an unknown profile field renders the decoder's refusal with real
//!   newlines and the complete expected-field list — the console rendering
//!   must not corrupt structural newlines into replacement characters or
//!   truncate the list the reader needs;
//! - a symlinked or over-1-MiB profile is refused by every command that reads
//!   one, and `--seed` (even `--seed 0`) is refused for this format;
//! - so is every content-level hostile profile: non-finite numbers, an
//!   unsupported schema version, an unknown field and a `[limits]` value
//!   above the AIPerf cap;
//! - an authored id carrying Markdown link syntax stays escaped in Markdown
//!   body fields and literal inside the Mermaid fence's own label grammar,
//!   while its newline is normalized, and a mixed-anchor fan-in is admitted by
//!   the real adapter as an accepted plan rather than an anchor error.

use std::process::{Command, Output};

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

/// A minimal schema-5 streams profile.
const SMOKE_PROFILE: &str =
    "schema_version = 5\nseed = 7\n\n[load]\nnum_sessions = 2\nconcurrent_sessions = 1\n";

fn graph(args: &[&str]) -> Output {
    Command::new(binary())
        .arg("graph")
        .args(args)
        .output()
        .expect("spawn aiperf graph")
}

#[test]
fn unsafe_identifier_visualization_matches_the_consumed_golden() {
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/graph_tools/unsafe-node-ids.conditional.yaml"
    );
    let output = graph(&[
        "visualize",
        fixture,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "mermaid",
        "--no-validate",
    ]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        output.stdout.as_slice(),
        include_bytes!("../goldens/graph_tools/visualize-unsafe-ids.mmd").as_slice()
    );
}

#[test]
fn control_bearing_ids_cross_the_real_adapter_without_console_injection() {
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("unsafe.conditional.yaml");
    let trace_id = "trace\u{1b}]0;title\u{7}\nOK: forged\u{2028}line";
    let node_id = "node\u{1b}[2J\u{7}\nOK: forged";
    // JSON is a YAML subset: its escaped control bytes become authored ids in
    // the real conditional adapter, rather than a hand-built inspection DTO.
    std::fs::write(
        &source,
        serde_json::to_vec(&serde_json::json!({
            "graph": {
                "state": {"out": {"type": "text"}},
                "nodes": {node_id: {"node_type": "llm", "prompt": ["hello"], "output": "out"}},
                "edges": [{"source": "START", "target": node_id}]
            },
            "traces": [{"id": trace_id}]
        }))
        .unwrap(),
    )
    .unwrap();
    let path = source.to_str().unwrap();
    let miss = graph(&[
        "visualize",
        path,
        "--graph-format",
        "conditional_graph",
        "--trace",
        "missing",
    ]);
    assert_eq!(miss.status.code(), Some(1), "{miss:?}");
    let stderr = String::from_utf8(miss.stderr).unwrap();
    assert!(
        stderr.starts_with("aiperf graph visualize: [trace-not-found]"),
        "{stderr:?}"
    );
    assert_eq!(stderr.lines().count(), 1, "{stderr:?}");
    assert!(!stderr.contains('\u{1b}'), "{stderr:?}");
    assert!(!stderr.contains('\u{7}'), "{stderr:?}");
    assert!(!stderr.contains('\u{2028}'), "{stderr:?}");
    let explained = graph(&["explain", path, "--graph-format", "conditional_graph"]);
    assert!(explained.status.success(), "{explained:?}");
    let text = String::from_utf8(explained.stdout).unwrap();
    assert!(!text.contains('\u{1b}'), "{text:?}");
    assert!(!text.contains('\u{7}'), "{text:?}");
    assert!(
        !text.lines().any(|line| line.starts_with("OK:")),
        "{text:?}"
    );
    let json = graph(&[
        "explain",
        path,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "json",
    ]);
    assert!(json.status.success(), "{json:?}");
    let parsed: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(parsed["programs"][0]["trace_id"], trace_id);
}

#[test]
fn visualize_output_file_keeps_an_authored_format_character() {
    // The `--output` file is the artifact the command produces, not a console
    // surface: an authored Cf character must survive there byte-exactly, while
    // the same rendering on stdout replaces it.
    let directory = tempfile::tempdir().unwrap();
    let source = directory.path().join("format.conditional.yaml");
    let node_id = "node\u{200c}\u{00ad}id";
    std::fs::write(
        &source,
        serde_json::to_vec(&serde_json::json!({
            "graph": {
                "state": {"out": {"type": "text"}},
                "nodes": {node_id: {"node_type": "llm", "prompt": ["hello"], "output": "out"}},
                "edges": [{"source": "START", "target": node_id}]
            },
            "traces": [{"id": "trace"}]
        }))
        .unwrap(),
    )
    .unwrap();
    let path = source.to_str().unwrap();
    let destination = directory.path().join("graph.mmd");

    let written = graph(&[
        "visualize",
        path,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "mermaid",
        "--no-validate",
        "--output",
        destination.to_str().unwrap(),
    ]);
    assert!(written.status.success(), "{written:?}");
    let file = std::fs::read_to_string(&destination).unwrap();
    assert!(
        file.contains(node_id),
        "the --output file must keep the authored bytes: {file:?}"
    );
    assert!(!file.contains('\u{FFFD}'), "{file:?}");

    let console = graph(&[
        "visualize",
        path,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "mermaid",
        "--no-validate",
    ]);
    assert!(console.status.success(), "{console:?}");
    let stdout = String::from_utf8(console.stdout).unwrap();
    assert!(
        !stdout.contains(node_id),
        "stdout must not carry the authored format character: {stdout:?}"
    );
    assert!(
        stdout.contains("node\u{FFFD}\u{FFFD}id"),
        "stdout must name the id with the hazard replaced: {stdout:?}"
    );
}

#[test]
fn markdown_escaping_keeps_an_authored_node_id_from_becoming_a_link() {
    // The `markdown-link-escape` fixture authors an id carrying Markdown link
    // syntax, an HTML tag and an authored newline. Markdown body fields must
    // escape the link syntax. The fenced Mermaid block uses Mermaid's own label
    // grammar, where brackets are literal label text rather than Markdown links.
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/graph_tools/markdown-link-escape.conditional.yaml"
    );
    let output = graph(&[
        "visualize",
        fixture,
        "--graph-format",
        "conditional_graph",
        "--output-format",
        "markdown",
    ]);
    assert!(output.status.success(), "{output:?}");
    let text = String::from_utf8(output.stdout).expect("stdout is UTF-8");
    let (before_mermaid, after_fence_start) = text
        .split_once("```mermaid\n")
        .expect("Markdown output has a Mermaid fence");
    let (mermaid, after_mermaid) = after_fence_start
        .split_once("```\n")
        .expect("the Mermaid fence closes");
    for markdown_body in [before_mermaid, after_mermaid] {
        assert!(!markdown_body.contains("[text](URL)"), "{text}");
        assert!(!markdown_body.contains("[alt](URL)"), "{text}");
    }
    assert!(after_mermaid.contains("\\[text\\]"), "{text}");
    assert!(
        mermaid.contains("[text](URL)![alt](URL)"),
        "Mermaid labels keep their own bracket syntax: {mermaid}"
    );
    assert!(text.contains("<br/>"), "{text}");
    assert!(!text.contains('\u{1b}'), "{text}");
    assert!(!text.contains('\u{7}'), "{text}");
}

#[test]
fn a_mixed_anchor_fan_in_validates_and_reaches_the_plan() {
    // The `mixed-anchor` fixture gives one target a completion-triggered and a
    // dispatch-triggered in-edge. It is a supported topology, so the real
    // conditional input must reach the validate renderer as an accepted plan
    // with no anchor issue rather than an error line.
    //
    // `graph validate` has no execution path; the release ordering that keeps
    // the dispatch deadline is proven by the graph executor's SimClock barrier
    // tests (`mixed_anchor_node_releases_at_the_later_dispatch_deadline_not_early`).
    let fixture = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/graph_tools/mixed-anchor.conditional.yaml"
    );
    let output = graph(&["validate", fixture, "--graph-format", "conditional_graph"]);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8(output.stdout).expect("stdout is UTF-8");
    assert!(!stdout.contains("mixed-anchor-fan-in"), "{stdout}");
    assert!(!stdout.contains("ERROR ["), "{stdout}");
    assert!(stdout.contains("OK: 0 errors, "), "{stdout}");
    assert!(!stdout.contains('\u{FFFD}'), "{stdout}");
}

#[test]
fn explain_json_is_byte_equal_to_the_exported_plan_summary() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("smoke.toml");
    std::fs::write(&profile, SMOKE_PROFILE).unwrap();
    let export = directory.path().join("plan");

    let exported = graph(&[
        "export-plan",
        profile.to_str().unwrap(),
        "--output",
        export.to_str().unwrap(),
    ]);
    assert!(
        exported.status.success(),
        "export-plan failed: {}",
        String::from_utf8_lossy(&exported.stderr)
    );

    let explained = graph(&[
        "explain",
        profile.to_str().unwrap(),
        "--graph-format",
        "generated_agent",
        "--output-format",
        "json",
    ]);
    assert!(
        explained.status.success(),
        "explain failed: {}",
        String::from_utf8_lossy(&explained.stderr)
    );

    let summary = std::fs::read(export.join("plan-summary.json")).unwrap();
    assert_eq!(
        explained.stdout, summary,
        "explain's JSON document must be byte-equal to plan-summary.json, trailing newline included"
    );
}

#[test]
fn a_malformed_limit_override_names_the_variable_in_the_json_envelope() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("smoke.toml");
    std::fs::write(&profile, SMOKE_PROFILE).unwrap();

    let output = Command::new(binary())
        .args(["graph", "explain"])
        .arg(&profile)
        .args([
            "--graph-format",
            "generated_agent",
            "--output-format",
            "json",
        ])
        .env("AIPERF_GENERATED_AGENT_MAX_NODES", "10k")
        .output()
        .expect("spawn aiperf graph");
    assert_eq!(
        output.status.code(),
        Some(1),
        "a malformed override is a runtime failure, exit 1: {output:?}"
    );

    let envelope: serde_json::Value = serde_json::from_slice(&output.stdout)
        .expect("JSON mode emits a parseable envelope on stdout");
    assert_eq!(envelope["schema_version"], "aiperf.graph.error.v1");
    assert_eq!(
        envelope["code"], "environment-invalid",
        "an environment-owned refusal must not be reported as a profile decode failure: {envelope}"
    );
    assert_eq!(
        envelope["details"]["variable"], "AIPERF_GENERATED_AGENT_MAX_NODES",
        "the envelope names the variable the way text mode's reason does: {envelope}"
    );
}

#[test]
fn an_unknown_profile_field_renders_newlines_and_the_full_expected_list() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("bad.toml");
    std::fs::write(&profile, "schema_version = 5\nturn_count = 3\n").unwrap();

    let output = graph(&[
        "validate",
        profile.to_str().unwrap(),
        "--graph-format",
        "generated_agent",
    ]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unknown field is a runtime failure, exit 1: {output:?}"
    );
    let stderr = String::from_utf8(output.stderr).expect("stderr is UTF-8");

    assert!(
        stderr.contains("unknown field `turn_count`"),
        "the refusal names the offending field: {stderr}"
    );
    assert!(
        stderr.contains("`limits`"),
        "the expected-field list is rendered in full, not truncated: {stderr}"
    );
    assert!(
        !stderr.contains('\u{FFFD}'),
        "no replacement characters corrupt the decoder's message: {stderr}"
    );
    assert!(
        !stderr.contains('…'),
        "this refusal is short enough to render without truncation: {stderr}"
    );
    // The TOML block's gutter appears on its own line only when the decoder's
    // newlines survive as newlines.
    assert!(
        stderr.lines().any(|line| line.trim() == "|"),
        "the decoder's multi-line block keeps its newlines: {stderr}"
    );
}

/// The profile read bound, as the shared reader enforces it.
const MAX_PROFILE_BYTES: usize = 1024 * 1024;

/// `SMOKE_PROFILE` padded past the 1 MiB read bound with a TOML comment, so
/// the only reason to refuse it is its size.
fn oversized_profile() -> String {
    format!("{SMOKE_PROFILE}# {}\n", "x".repeat(MAX_PROFILE_BYTES))
}

/// The three inspection entry points that read a profile, as argv after
/// `graph`, with `{profile}` and `{output}` placeholders.
const READING_COMMANDS: [&[&str]; 3] = [
    &["validate", "{profile}", "--graph-format", "generated_agent"],
    &["explain", "{profile}", "--graph-format", "generated_agent"],
    &["export-plan", "{profile}", "--output", "{output}"],
];

fn run_reading_command(
    template: &[&str],
    profile: &std::path::Path,
    output: &std::path::Path,
) -> Output {
    let args: Vec<String> = template
        .iter()
        .map(|arg| match *arg {
            "{profile}" => profile.display().to_string(),
            "{output}" => output.display().to_string(),
            other => other.to_owned(),
        })
        .collect();
    Command::new(binary())
        .arg("graph")
        .args(&args)
        .output()
        .expect("spawn aiperf graph")
}

/// A symlinked profile is refused by every inspection command, exactly as
/// `aiperf profile` refuses it: the graph commands hand the reader the path
/// the user gave, not a canonicalized one, so the no-follow open sees the
/// link. The control reads the link's own target through the same commands,
/// so the refusal is the link's and not the profile's.
#[cfg(unix)]
#[test]
fn every_inspection_command_refuses_a_symlinked_profile() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("smoke.toml");
    std::fs::write(&target, SMOKE_PROFILE).unwrap();
    let link = directory.path().join("link.toml");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    for (index, template) in READING_COMMANDS.iter().enumerate() {
        let accepted = run_reading_command(
            template,
            &target,
            &directory.path().join(format!("plan-ok-{index}")),
        );
        assert!(
            accepted.status.success(),
            "{template:?} on the regular file: {accepted:?}"
        );

        let output_dir = directory.path().join(format!("plan-link-{index}"));
        let refused = run_reading_command(template, &link, &output_dir);
        assert_eq!(
            refused.status.code(),
            Some(1),
            "{template:?} must refuse the symlink: {refused:?}"
        );
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            stderr.contains("not a regular file") && stderr.contains("symlink"),
            "{template:?}: the refusal names the no-follow guard: {stderr}"
        );
        assert!(
            !output_dir.join("plan-summary.json").exists(),
            "{template:?}: a refused profile writes no plan"
        );
    }
}

/// The export refusal exposes the no-follow policy without writing through the link.
#[cfg(unix)]
#[test]
fn export_refuses_a_symlinked_output_directory_without_writing() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("smoke.toml");
    std::fs::write(&profile, SMOKE_PROFILE).unwrap();
    let target = directory.path().join("target");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("sentinel"), b"unchanged").unwrap();
    let link = directory.path().join("export-link");
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let refused = run_reading_command(READING_COMMANDS[2], &profile, &link);

    assert_eq!(refused.status.code(), Some(1), "{refused:?}");
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr
            .lines()
            .any(|line| line.contains("reason:") && line.contains("no-follow")),
        "the CLI reason must name the policy: {stderr}"
    );
    assert!(stderr.contains("symlink"), "{stderr}");
    let entries: Vec<_> = std::fs::read_dir(&target)
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert_eq!(entries, vec![std::ffi::OsString::from("sentinel")]);
    assert_eq!(
        std::fs::read(target.join("sentinel")).unwrap(),
        b"unchanged"
    );
    assert!(
        std::fs::symlink_metadata(&link)
            .unwrap()
            .file_type()
            .is_symlink()
    );
}

/// A dangling output link, or a link to a regular file, is refused by the
/// no-follow policy. `create_dir_all` would follow the link and fail with
/// `File exists`, which reports a path bug instead of the policy, so the
/// directory is created only when the output is not a symlink.
#[cfg(unix)]
#[test]
fn export_refuses_a_dangling_or_file_target_output_link_by_policy() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("smoke.toml");
    std::fs::write(&profile, SMOKE_PROFILE).unwrap();
    let file = directory.path().join("a-file");
    std::fs::write(&file, b"not a directory").unwrap();
    let dangling = directory.path().join("dangling-link");
    std::os::unix::fs::symlink(directory.path().join("missing"), &dangling).unwrap();
    let to_file = directory.path().join("file-link");
    std::os::unix::fs::symlink(&file, &to_file).unwrap();

    for link in [&dangling, &to_file] {
        let refused = run_reading_command(READING_COMMANDS[2], &profile, link);
        assert_eq!(
            refused.status.code(),
            Some(1),
            "{}: {refused:?}",
            link.display()
        );
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            stderr
                .lines()
                .any(|line| line.contains("reason:") && line.contains("no-follow")),
            "{}: the CLI reason must name the policy: {stderr}",
            link.display()
        );
        assert!(
            !stderr.contains("creating output directory"),
            "{}: the refusal is the no-follow policy, not create_dir_all: {stderr}",
            link.display()
        );
        assert!(
            std::fs::symlink_metadata(link)
                .unwrap()
                .file_type()
                .is_symlink(),
            "{}: the link is untouched",
            link.display()
        );
    }
    assert_eq!(std::fs::read(&file).unwrap(), b"not a directory");
}

/// A source that exists but is neither a regular file nor a directory — a Unix
/// socket here — is refused because of what the filesystem reports, not because
/// of how the argument is spelled. That is the runtime-failure class (exit 1).
/// The lexical refusals for stdin and remote sources stay usage errors (exit 2)
/// because argv alone decides them.
#[cfg(unix)]
#[test]
fn a_special_file_source_is_a_runtime_failure_and_lexical_sources_stay_usage_errors() {
    let directory = tempfile::tempdir().unwrap();
    // Binding a socket creates a filesystem object that `fs::metadata` reports
    // as neither a file nor a directory. Pure std: no privileges, no external
    // tool, and no dependence on `/dev/null` being a character device.
    let socket = directory.path().join("source.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&socket)
        .expect("bind a unix socket as the special-file fixture");
    let metadata = std::fs::metadata(&socket).expect("the socket exists");
    assert!(
        !metadata.is_file() && !metadata.is_dir(),
        "the fixture must be a special file: {metadata:?}"
    );

    let refused = graph(&[
        "validate",
        socket.to_str().unwrap(),
        "--graph-format",
        "generated_agent",
    ]);
    assert_eq!(
        refused.status.code(),
        Some(1),
        "an existing special file is a filesystem-dependent runtime failure, exit 1: {refused:?}"
    );
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains("regular file or directory"),
        "the refusal names the accepted kinds: {stderr}"
    );

    // Lexical controls: these are decided from argv alone, so they keep the
    // usage class even though they name no existing object.
    for source in [
        "-",
        "https://example.invalid/graph.jsonl",
        "hf://org/repo/graph.jsonl",
    ] {
        let refused = graph(&["validate", source, "--graph-format", "generated_agent"]);
        assert_eq!(
            refused.status.code(),
            Some(2),
            "{source:?} is a lexical source refusal, exit 2: {refused:?}"
        );
    }
}

/// A profile over the 1 MiB read bound is refused, not truncated, by every
/// inspection command — including `explain` and `export-plan`, which read it
/// on the CLI side rather than through the run's adapter.
#[test]
fn every_inspection_command_refuses_a_profile_over_one_mebibyte() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("huge.toml");
    let contents = oversized_profile();
    let profile_bytes = contents.len();
    std::fs::write(&profile, contents).unwrap();

    for (index, template) in READING_COMMANDS.iter().enumerate() {
        let output_dir = directory.path().join(format!("plan-{index}"));
        let refused = run_reading_command(template, &profile, &output_dir);
        assert_eq!(
            refused.status.code(),
            Some(1),
            "{template:?} must refuse an oversized profile: {refused:?}"
        );
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            stderr.contains(&format!(
                "artifact is {profile_bytes} bytes, over the {MAX_PROFILE_BYTES}-byte limit"
            )),
            "{template:?}: the refusal names the actual size and read bound: {stderr}"
        );
        assert!(
            !output_dir.join("plan-summary.json").exists(),
            "{template:?}: a refused profile writes no plan"
        );
    }
}

/// `--seed` is refused for generated_agent even at the lowering default's own
/// value: the profile's `seed` decides the plan, so an explicit `--seed 0`
/// would be accepted and silently ignored. Omitting the flag is accepted.
#[test]
fn an_explicit_seed_zero_is_refused_for_generated_agent() {
    let directory = tempfile::tempdir().unwrap();
    let profile = directory.path().join("smoke.toml");
    std::fs::write(&profile, SMOKE_PROFILE).unwrap();

    for command in ["validate", "explain"] {
        let omitted = graph(&[
            command,
            profile.to_str().unwrap(),
            "--graph-format",
            "generated_agent",
        ]);
        assert!(omitted.status.success(), "{command}: {omitted:?}");

        let explicit = graph(&[
            command,
            profile.to_str().unwrap(),
            "--graph-format",
            "generated_agent",
            "--seed",
            "0",
            "--output-format",
            "json",
        ]);
        assert_eq!(explicit.status.code(), Some(2), "{command}: {explicit:?}");
        let envelope: serde_json::Value = serde_json::from_slice(&explicit.stdout)
            .unwrap_or_else(|error| panic!("{command}: JSON envelope: {error}: {explicit:?}"));
        assert_eq!(
            envelope["code"], "option-not-applicable",
            "{command}: {envelope}"
        );
    }
}

/// Every content-level hostile profile, each built from `SMOKE_PROFILE` so the
/// edit is the only thing wrong with it, with the fragment its refusal must
/// contain.
fn hostile_profiles() -> Vec<(&'static str, String, String)> {
    let cap = aiperf_workloads::graph::generated_agent::limits()
        .expect("the effective generated-agent limits")
        .max_nodes;
    let edited = |from: &str, to: &str| {
        assert!(SMOKE_PROFILE.contains(from), "SMOKE_PROFILE has {from:?}");
        SMOKE_PROFILE.replacen(from, to, 1)
    };
    vec![
        (
            "nan-probability",
            format!("{SMOKE_PROFILE}[behavior]\ntool_probability = nan\n"),
            "invalid `tool_probability`: must be between zero and one".to_owned(),
        ),
        (
            "inf-fraction",
            format!("{SMOKE_PROFILE}[compaction]\ntrigger_fraction = inf\n"),
            "invalid `compaction.trigger_fraction`: must be between zero and one".to_owned(),
        ),
        (
            "schema-3",
            edited("schema_version = 5", "schema_version = 3"),
            "unsupported generator schema version 3, expected 5".to_owned(),
        ),
        (
            "unknown-field",
            edited("seed = 7\n", "seed = 7\nturn_count = 3\n"),
            "unknown field `turn_count`".to_owned(),
        ),
        (
            "max-nodes-above-cap",
            format!("{SMOKE_PROFILE}[limits]\nmax_nodes = {}\n", cap + 1),
            format!(
                "`limits.max_nodes` is {}, above the AIPerf cap of {cap}",
                cap + 1
            ),
        ),
    ]
}

/// Every content-level hostile profile is refused by every inspection command
/// with the planner's reason, and no plan is written. The control reads the
/// unedited profile through the same commands first, so each refusal is the
/// edit's and not the command's.
#[test]
fn every_inspection_command_refuses_every_hostile_profile() {
    let directory = tempfile::tempdir().unwrap();
    let control = directory.path().join("smoke.toml");
    std::fs::write(&control, SMOKE_PROFILE).unwrap();
    for (index, template) in READING_COMMANDS.iter().enumerate() {
        let accepted = run_reading_command(
            template,
            &control,
            &directory.path().join(format!("plan-ok-{index}")),
        );
        assert!(
            accepted.status.success(),
            "{template:?} on the unedited profile: {accepted:?}"
        );
    }

    for (name, text, reason) in hostile_profiles() {
        let profile = directory.path().join(format!("{name}.toml"));
        std::fs::write(&profile, text).unwrap();
        for (index, template) in READING_COMMANDS.iter().enumerate() {
            let output_dir = directory.path().join(format!("plan-{name}-{index}"));
            let refused = run_reading_command(template, &profile, &output_dir);
            assert_eq!(
                refused.status.code(),
                Some(1),
                "{name}: {template:?} must refuse: {refused:?}"
            );
            let stderr = String::from_utf8_lossy(&refused.stderr);
            assert!(
                stderr.contains(&reason),
                "{name}: {template:?}: the refusal names {reason:?}: {stderr}"
            );
            assert!(
                !output_dir.join("plan-summary.json").exists(),
                "{name}: {template:?}: a refused profile writes no plan"
            );
        }
    }
}
