// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Exercises `aiperf playback {build,inspect,verify}` through the
//! exact compiled `aiperf` binary against a real bundle on disk, proving the
//! CLI boundary end to end rather than only the library it wraps.

use std::path::Path;
use std::process::Command;

use aiperf_results::playback::{
    ArtifactDescriptor, BundleContent, EventDetail, ModelCallDetail, PlaybackEventV1,
    PlaybackOutcomeAxes, write_bundle,
};

fn aiperf_binary() -> &'static Path {
    Path::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
}

fn build_golden_bundle(dir: &Path) {
    let events = vec![
        PlaybackEventV1 {
            event_id: "ev-0".to_owned(),
            sequence: 0,
            offset_ns: 0,
            parent_event_ids: vec![],
            detail: EventDetail::ExecutionStarted {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
            },
        },
        PlaybackEventV1 {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            offset_ns: 1_000,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: EventDetail::ModelCallTerminal(ModelCallDetail {
                trace_id: "trace-a".to_owned(),
                request_digest: Some(
                    "0000000000000000000000000000000000000000000000000000000000000001".to_owned(),
                ),
                response_digest: Some(
                    "0000000000000000000000000000000000000000000000000000000000000002".to_owned(),
                ),
                elapsed_ns: Some(900),
                input_tokens: Some(8),
                output_tokens: Some(16),
                retry: None,
                status_class: "completed".to_owned(),
            }),
        },
        PlaybackEventV1 {
            event_id: "ev-2".to_owned(),
            sequence: 2,
            offset_ns: 1_200,
            parent_event_ids: vec!["ev-1".to_owned()],
            detail: EventDetail::ExecutionTerminal {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "succeeded".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
                terminal_reason: "completed".to_owned(),
            },
        },
    ];
    let artifacts = vec![ArtifactDescriptor {
        digest: "0000000000000000000000000000000000000000000000000000000000000003".to_owned(),
        length: 64,
        role: "trace".to_owned(),
    }];
    write_bundle(
        dir,
        &BundleContent {
            bundle_id: "cli-e2e-bundle",
            execution_id: "cli-e2e-attempt",
            source_definition_digest: "0000000000000000000000000000000000000000000000000000000000000004",
            source_kind: "recorded_agent_replay",
            result_state: "succeeded",
            integrity_state: "verified",
            comparability: true,
            redaction_policy: "aiperf.playback.v1",
            events: &events,
            artifacts: &artifacts,
        },
    )
    .expect("golden fixture must write cleanly");
}

#[test]
fn verify_inspect_and_build_succeed_through_the_native_binary() {
    let dir = tempfile::tempdir().unwrap();
    build_golden_bundle(dir.path());

    let verify = Command::new(aiperf_binary())
        .args(["playback", "verify", "--input"])
        .arg(dir.path())
        .output()
        .expect("run aiperf playback verify");
    assert!(
        verify.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let verify_stdout = String::from_utf8_lossy(&verify.stdout);
    assert!(verify_stdout.contains("cli-e2e-bundle"));

    let inspect = Command::new(aiperf_binary())
        .args(["playback", "inspect", "--input"])
        .arg(dir.path())
        .output()
        .expect("run aiperf playback inspect");
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let json: serde_json::Value =
        serde_json::from_slice(&inspect.stdout).expect("inspect must emit valid canonical JSON");
    assert_eq!(json["summary"]["bundle_id"], "cli-e2e-bundle");
    assert_eq!(json["summary"]["event_count"], 3);

    let output_path = dir.path().parent().unwrap().join(format!(
        "{}-review.html",
        dir.path().file_name().unwrap().to_string_lossy()
    ));
    let build = Command::new(aiperf_binary())
        .args(["playback", "build", "--input"])
        .arg(dir.path())
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("run aiperf playback build");
    assert!(
        build.status.success(),
        "build failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let html = std::fs::read_to_string(&output_path).expect("build must write the output file");
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.contains("cli-e2e-bundle"));
    std::fs::remove_file(&output_path).ok();

    // Rendering twice from the same bundle must be byte-identical.
    let build_again = Command::new(aiperf_binary())
        .args(["playback", "build", "--input"])
        .arg(dir.path())
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("run aiperf playback build a second time");
    assert!(build_again.status.success());
    let html_again = std::fs::read_to_string(&output_path).unwrap();
    assert_eq!(
        html, html_again,
        "rendering must be deterministic across runs"
    );
    std::fs::remove_file(&output_path).ok();
}

#[test]
fn build_refuses_an_output_path_inside_the_input_bundle() {
    let dir = tempfile::tempdir().unwrap();
    build_golden_bundle(dir.path());

    let output_inside = dir.path().join("review.html");
    let build = Command::new(aiperf_binary())
        .args(["playback", "build", "--input"])
        .arg(dir.path())
        .arg("--output")
        .arg(&output_inside)
        .output()
        .expect("run aiperf playback build");
    assert!(
        !build.status.success(),
        "build must refuse an output path inside the input bundle"
    );
    assert!(!output_inside.exists());
}

#[test]
fn corrupted_bundle_fails_verify_and_build_through_the_native_binary() {
    let dir = tempfile::tempdir().unwrap();
    build_golden_bundle(dir.path());

    let ledger_path = dir.path().join("ledger.jsonl");
    let mut bytes = std::fs::read(&ledger_path).unwrap();
    let flip_index = bytes.len() / 2;
    bytes[flip_index] ^= 0xFF;
    std::fs::write(&ledger_path, &bytes).unwrap();

    let verify = Command::new(aiperf_binary())
        .args(["playback", "verify", "--input"])
        .arg(dir.path())
        .output()
        .expect("run aiperf playback verify");
    assert!(
        !verify.status.success(),
        "verify must fail on a corrupted ledger"
    );

    let output_path = dir.path().parent().unwrap().join(format!(
        "{}-corrupted.html",
        dir.path().file_name().unwrap().to_string_lossy()
    ));
    let build = Command::new(aiperf_binary())
        .args(["playback", "build", "--input"])
        .arg(dir.path())
        .arg("--output")
        .arg(&output_path)
        .output()
        .expect("run aiperf playback build");
    assert!(
        !build.status.success(),
        "build must fail on a corrupted ledger rather than render a partial page"
    );
    assert!(
        !output_path.exists(),
        "a failed build must not leave a partial output file"
    );
}

/// A bundle whose identities carry control characters. `validate_identity`
/// bounds an identity's length and rejects a blank one, but it does not
/// restrict its characters, so a bundle can legitimately carry `\n`, `\r`, or
/// an ANSI escape in `bundle_id`, `execution_id`, or a detail label. The
/// bundle is a report that "can be carried outside the execution environment"
/// so the text surfaces
/// must render those values as text instead of letting them drive the
/// terminal or forge a line of the report.
fn build_hostile_bundle(dir: &Path) {
    let events = vec![
        PlaybackEventV1 {
            event_id: "ev-0".to_owned(),
            sequence: 0,
            offset_ns: 0,
            parent_event_ids: vec![],
            detail: EventDetail::ExecutionStarted {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
            },
        },
        PlaybackEventV1 {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            offset_ns: 1_000,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: EventDetail::ModelCallTerminal(ModelCallDetail {
                trace_id: "trace\nrow-injected".to_owned(),
                request_digest: None,
                response_digest: None,
                elapsed_ns: Some(900),
                input_tokens: Some(8),
                output_tokens: Some(16),
                retry: None,
                status_class: "completed".to_owned(),
            }),
        },
        PlaybackEventV1 {
            event_id: "ev-2".to_owned(),
            sequence: 2,
            offset_ns: 1_200,
            parent_event_ids: vec!["ev-1".to_owned()],
            detail: EventDetail::ExecutionTerminal {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "succeeded".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
                terminal_reason: "completed".to_owned(),
            },
        },
    ];
    write_bundle(
        dir,
        &BundleContent {
            bundle_id: "cli-e2e-bundle\x1b[2J",
            // The `\n` forges a second `ok:` line; the `\r` would return the
            // carriage and overwrite the header it is printed in. Both must
            // reach the terminal escaped, and each pins a distinct surface.
            execution_id: "attempt\nok: bundle forged execution — 3 events, 0 artifacts, comparable: true\rforged",
            source_definition_digest: "0000000000000000000000000000000000000000000000000000000000000004",
            source_kind: "source\u{202e}\u{200b}\u{e0001}",
            result_state: "succeeded\rstate",
            integrity_state: "verified\u{1b}[2J",
            comparability: true,
            redaction_policy: "aiperf.playback.v1",
            events: &events,
            artifacts: &[],
        },
    )
    .expect("hostile fixture must write cleanly");
}

/// The two text surfaces must escape bundle-derived values with the
/// repository's shared `terminal_safe` (the core `fsio::text` module), which
/// covers controls and the bidi/zero-width/tag format characters. `compare` and
/// `speed-bench-report` reach that same policy through
/// `aiperf::tui::text::escape_control`
/// (`compare` and `speed_bench` in the `aiperf` binary), which delegates to it.
///
/// A raw escape would drive the terminal; a raw newline would split a timeline
/// row and, in `verify`, forge a second `ok:` line that reads as a second
/// successful verification of a bundle that was never verified twice.
#[test]
fn text_and_verify_surfaces_render_bundle_identities_as_text() {
    let dir = tempfile::tempdir().unwrap();
    build_hostile_bundle(dir.path());

    let inspect = Command::new(aiperf_binary())
        .args(["playback", "inspect", "--input"])
        .arg(dir.path())
        .args(["--output-format", "text"])
        .output()
        .expect("run aiperf playback inspect --output-format text");
    assert!(
        inspect.status.success(),
        "inspect failed: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let text = String::from_utf8_lossy(&inspect.stdout).into_owned();
    let raw_controls: Vec<char> = text
        .chars()
        .filter(|character| character.is_control() && *character != '\n')
        .collect();
    assert!(
        raw_controls.is_empty(),
        "a bundle value reached the text surface raw ({raw_controls:?}):\n{text:?}"
    );
    assert!(
        text.contains("\\u{1b}"),
        "the ESC in the bundle id is shown literally:\n{text:?}"
    );
    assert!(
        text.contains("\\n"),
        "the newline in the trace id is shown literally:\n{text:?}"
    );

    assert!(
        text.contains("model call trace\\nrow-injected (completed)"),
        "{text:?}"
    );
    assert!(
        text.contains(
            "execution attempt\\nok: bundle forged execution — 3 events, 0 artifacts, comparable: true\\rforged source"
        ),
        "the newline and carriage return in the header execution id are shown literally:\n{text:?}"
    );
    assert!(
        text.contains("source source\\u{202e}\\u{200b}\\u{e0001}"),
        "{text:?}"
    );
    assert!(text.contains("result succeeded\\rstate"), "{text:?}");
    assert!(text.contains("integrity verified\\u{1b}[2J"), "{text:?}");
    for character in ['\u{202e}', '\u{200b}', '\u{e0001}'] {
        assert!(!text.contains(character), "{text:?}");
    }
    let verify = Command::new(aiperf_binary())
        .args(["playback", "verify", "--input"])
        .arg(dir.path())
        .output()
        .expect("run aiperf playback verify");
    assert!(
        verify.status.success(),
        "verify failed: {}",
        String::from_utf8_lossy(&verify.stderr)
    );
    let verify_text = String::from_utf8_lossy(&verify.stdout).into_owned();
    assert!(verify_text.contains("ok: bundle cli-e2e-bundle\\u{1b}[2J execution attempt\\n"));
    assert!(verify_text.contains("(source\\u{202e}\\u{200b}\\u{e0001})"));
    // The hostile execution id embeds the plain "— 3 events, …" tail, so only
    // the escaped carriage return that follows it proves the value was escaped.
    assert!(verify_text.contains("comparable: true\\rforged (source"));
    assert_eq!(
        verify_text
            .lines()
            .filter(|line| line.starts_with("ok:"))
            .count(),
        1,
        "a bundle identity must not forge a second `ok:` line:\n{verify_text:?}"
    );
    assert!(
        !verify_text
            .chars()
            .any(|character| character.is_control() && character != '\n'),
        "a bundle value reached the verify surface raw:\n{verify_text:?}"
    );
}

#[test]
fn malformed_manifest_paths_are_terminal_safe_on_every_error_surface() {
    let dir = tempfile::tempdir().unwrap();
    build_golden_bundle(dir.path());
    let path = dir.path().join("manifest.json");
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    let mut entry = manifest["files"][0].clone();
    entry["path"] = serde_json::json!("x\u{1b}[2J\nforged\u{202e}\u{200b}\u{e0001}");
    manifest["files"] = serde_json::json!([entry.clone(), entry]);
    std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    for leaf in ["verify", "inspect", "build"] {
        let mut command = Command::new(aiperf_binary());
        command.args(["playback", leaf, "--input"]).arg(dir.path());
        if leaf == "build" {
            command.arg("--output").arg(dir.path().join("unused.html"));
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        let text = String::from_utf8(output.stderr).unwrap();
        assert!(text.contains("duplicate file entry"), "{text:?}");
        assert!(text.contains("\\u{1b}"), "{text:?}");
        for character in ['\u{1b}', '\u{202e}', '\u{200b}', '\u{e0001}'] {
            assert!(!text.contains(character), "{text:?}");
        }
        assert!(
            !text.lines().any(|line| line.starts_with("forged")),
            "{text:?}"
        );
    }
}

/// A bundle that cannot be inspected is a runtime failure, not a usage error:
/// the outcome depends on the filesystem, not on argv. The documented
/// exit-code policy reserves `2` for argv-shape refusals decided from the
/// command line alone (`docs/rust/reference/cli-exit-codes.md`), and the sibling
/// `inspect` and `build` leaves already report the same unreadable bundle at
/// `1`. `verify` must agree instead of reclassifying it as a usage error, so a
/// caller that distinguishes usage from runtime failures is not misled by
/// which playback leaf it happened to invoke. Pinned through the compiled
/// binary because the exit code is decided at the process boundary.
#[test]
fn a_missing_bundle_exits_one_for_every_playback_leaf() {
    let missing = "/nonexistent/aiperf-playback-bundle";
    for (leaf, argv) in [
        ("inspect", vec!["playback", "inspect", "--input", missing]),
        ("verify", vec!["playback", "verify", "--input", missing]),
        (
            "build",
            vec![
                "playback",
                "build",
                "--input",
                missing,
                "--output",
                "/nonexistent/aiperf-playback-bundle.html",
            ],
        ),
    ] {
        let output = Command::new(aiperf_binary())
            .args(&argv)
            .output()
            .unwrap_or_else(|error| panic!("run aiperf {leaf}: {error}"));
        assert_eq!(
            output.status.code(),
            Some(1),
            "`aiperf {leaf}` on a missing bundle must be a runtime failure (1), \
             not a usage error (2); stderr:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            output.stdout.is_empty(),
            "`aiperf {leaf}` writes no report to stdout on failure; stdout:\n{}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
