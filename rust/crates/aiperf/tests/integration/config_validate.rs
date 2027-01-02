// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! `aiperf config validate` reports the native command's success sentence and
//! non-fatal warnings from its native Config-v2 validation path.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use aiperf_engine::capture::accuracy::registry::AccuracyRegistry;

/// The returned `TempDir` guard removes the directory when the test ends;
/// binding it (`let (_dir, path) = ...`) is what keeps the file alive.
fn write_config(name: &str, body: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join(name);
    std::fs::write(&path, body).expect("write config");
    (dir, path)
}

fn validate(path: &Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .output()
    .expect("run aiperf config validate")
}

fn validate_from_config_dir(path: &Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .current_dir(path.parent().expect("config path has a parent"))
    .output()
    .expect("run isolated aiperf config validate")
}

/// The `adaptive_scale` fields that are required but are not the rule under
/// test. `ConfigAdaptiveScale` declares `assessment_period`,
/// `min_completed_requests` and `strategy` without serde defaults
/// (the workloads crate's canonical phase options), and the generated
/// fragment is decoded before the configuration reaches `validate()`, so a
/// fixture that omits them fails at typed decode instead of exercising the
/// admission rule it names.
const ADAPTIVE_SCALE_REQUIRED_TAIL: &str = "      assessment_period: 1\n      min_completed_requests: 1\n      strategy: {type: ramp_until_fail, step_policy: sla_margin, base_step: 1, max_step_multiplier: 1}\n";

#[test]
fn adaptive_scale_multifault_precedence_reaches_config_validate() {
    for (phase, control, sla, expected) in [
        (
            "type: concurrency\n    concurrency: 8",
            "{variable: concurrency, min: 1, max: 1}",
            "{}",
            "requires an explicit duration",
        ),
        (
            "type: fixed_schedule\n    duration: 30",
            "{variable: concurrency, min: 1, max: 1}",
            "{}",
            "requires phase-level sla filters",
        ),
        (
            "type: poisson\n    rate: 5\n    concurrency: 8\n    prefillConcurrency: 4\n    duration: 30\n    prefillRamp: 5s",
            "{variable: prefill_concurrency, min: 1, max: 64}",
            "{request_latency: {p99: {le: 1000}}}",
            "cannot be combined with prefill_ramp",
        ),
        (
            "type: concurrency\n    concurrency: 8\n    duration: 30\n    excludeFromResults: true",
            "{variable: concurrency, min: 1, max: 8}",
            "{request_latency: {p99: {le: 1000}}}",
            "must be false for kind 'profiling'",
        ),
    ] {
        let body = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n    name: profiling\n    {phase}\n    sla: {sla}\n    adaptive_scale:\n      control: {control}\n      sustain_duration: 5\n{ADAPTIVE_SCALE_REQUIRED_TAIL}"
        );
        let (_directory, path) = write_config("adaptive-multifault.yaml", &body);
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "{output:?}"
        );
    }
}

#[test]
fn adaptive_scale_phase_sla_is_validated_through_the_cli() {
    for (sla, expected) in [
        ("{}", Some("requires phase-level sla filters")),
        (
            "{goodput: {avg: {ge: 1}}}",
            Some("quality goodput SLA requires"),
        ),
        ("{typo: {p99: {le: 10}}}", Some("got \"typo\"")),
        (
            "{ttft: {p98: {le: 10}}}",
            Some("unsupported adaptive SLA statistic"),
        ),
        (
            "{request_latency: {p99: {le: 1000}}, goodput: {avg: {ge: 1}}}",
            None,
        ),
    ] {
        let body = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n    type: concurrency\n    concurrency: 8\n    duration: 30\n    sla: {sla}\n    adaptive_scale:\n      control: {{variable: concurrency, min: 1, max: 8}}\n      sustain_duration: 5\n{ADAPTIVE_SCALE_REQUIRED_TAIL}"
        );
        let (_directory, path) = write_config("adaptive-sla.yaml", &body);
        let output = validate(&path);
        if let Some(expected) = expected {
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(expected),
                "{output:?}"
            );
        } else {
            assert!(output.status.success(), "{output:?}");
        }
    }
}

#[test]
fn adaptive_scale_prefill_default_maximum_is_usable_and_ranges_are_strict() {
    for maximum in [None, Some(8), Some(1), Some(0)] {
        let maximum_field = maximum.map_or_else(String::new, |value| format!(", max: {value}"));
        let body = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n    type: poisson\n    rate: 5\n    concurrency: 8\n    prefill_concurrency: 4\n    duration: 30\n    sla: {{request_latency: {{p99: {{le: 1000}}}}}}\n    adaptive_scale:\n      control: {{variable: prefill_concurrency, min: 1{maximum_field}}}\n      sustain_duration: 5\n{ADAPTIVE_SCALE_REQUIRED_TAIL}"
        );
        let (_directory, path) = write_config("adaptive-prefill.yaml", &body);
        let output = validate(&path);
        if maximum.is_none_or(|maximum| maximum > 1) {
            assert!(output.status.success(), "{output:?}");
            let expanded = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "config",
                "expand",
                path.to_str().unwrap(),
                "--full",
                "--format",
                "json",
            ])
            .output()
            .expect("expand the inferred prefill maximum");
            assert!(expanded.status.success(), "{expanded:?}");
            let document: serde_json::Value = serde_json::from_slice(&expanded.stdout).unwrap();
            assert_eq!(
                document["variations"][0]["benchmark"]["phases"][0]["adaptive_scale"]["maximum"],
                8
            );
        } else {
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("control.max must be > control.min"),
                "{output:?}"
            );
        }
    }
}

/// Non-Unicode `NO_COLOR` is still a non-empty native environment value, so it
/// must outrank `CLICOLOR_FORCE` through the real environment reader, not just
/// the pure color predicate.
///
/// The color-capable help witness is `profile --help`: clap renders it through
/// `anstream`'s `Auto` choice, which consults the same
/// `anstyle_query::no_color()`/`clicolor_force()` readers. Root `aiperf --help`
/// is a deliberately plain raw banner (`dispatch::print_help`, pinned by
/// `cli_help_surface.rs`) and never emits color, so it cannot witness this.
#[cfg(unix)]
#[test]
fn non_unicode_no_color_outranks_force_in_help_and_config_diagnostics() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    let (_dir, path) = write_config("invalid-color.yaml", "schemaVersion: [\n");
    for no_color in [OsString::new(), OsString::from_vec(vec![0xff])] {
        let expected_color = no_color.is_empty();
        for args in [
            vec!["profile", "--help"],
            vec![
                "config",
                "validate",
                path.to_str().expect("UTF-8 fixture path"),
            ],
        ] {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(&args)
            .env("NO_COLOR", &no_color)
            .env("CLICOLOR_FORCE", "1")
            .env_remove("CLICOLOR")
            .env("TERM", "xterm-256color")
            .output()
            .expect("run native color witness");
            let bytes = if args[0] == "profile" {
                assert!(output.status.success(), "{output:?}");
                &output.stdout
            } else {
                assert_eq!(output.status.code(), Some(1), "{output:?}");
                assert!(
                    String::from_utf8_lossy(&output.stderr).contains("aiperf: config invalid"),
                    "{output:?}"
                );
                &output.stderr
            };
            assert_eq!(
                bytes.windows(2).any(|pair| pair == b"\x1b["),
                expected_color,
                "{args:?} with NO_COLOR={no_color:?}: {output:?}"
            );
        }
    }
}

#[test]
fn adaptive_scale_default_trajectory_weka_refusal_reaches_config_validate() {
    let directory = tempfile::tempdir().expect("create WEKA adaptive fixture");
    let trace = directory.path().join("trace.json");
    std::fs::write(&trace, "{}\n").expect("write source placeholder; validation does not load it");
    let body = format!(
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{type: file, path: {}, format: weka_trace}}\n  phases:\n    type: concurrency\n    concurrency: 8\n    duration: 30\n    sla: {{request_latency: {{p99: {{le: 1000}}}}}}\n    adaptive_scale:\n      control: {{variable: concurrency, min: 1, max: 8}}\n      sustain_duration: 5\n{ADAPTIVE_SCALE_REQUIRED_TAIL}",
        trace.display()
    );
    let path = directory.path().join("adaptive-weka.yaml");
    std::fs::write(&path, body).expect("write adaptive WEKA config");
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("trajectory replay engine (agentic_replay)"),
        "{output:?}"
    );
}

/// The resolved `input_config` copy a `profile` run writes beside its
/// artifacts, read back as JSON. It mirrors `resolved_input` in
/// `native_profile_dataset_options`, which is what pins the resolved dataset
/// projection for CLI-shaping tests.
fn resolved_input_config(artifact_dir: &Path) -> serde_json::Value {
    std::fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(|entry| entry.ok())
        .filter_map(|entry| std::fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .find_map(|document| document.get("input_config").cloned())
        .expect("find resolved input_config summary")
}

#[test]
fn video_audio_hz_edges_normalize_into_the_shared_guard() {
    use aiperf_core::config::model::dataset::VideoAudio;
    use aiperf_workloads::resolve::options::config::values::normalize_sample_rate_khz;

    for (hz, khz, valid) in [
        (8000.0, 8.0, true),
        (96000.0, 96.0, true),
        (7999.0, 7.999, false),
        (96001.0, 96.001, false),
    ] {
        let normalized = normalize_sample_rate_khz(hz);
        assert_eq!(normalized, khz, "{hz} Hz");
        assert_eq!(VideoAudio::sample_rate_is_valid(normalized), valid);
    }
}

#[test]
fn video_audio_rate_refusal_precedes_profile_synthesis() {
    // `batchSize: 1` makes the video subtable genuinely enabled, so the guard
    // is exercised against a dataset that would otherwise synthesize media.
    // `batchSize` defaults to 0 ("Set to 0 to disable video inputs"), and a
    // disabled subtable never constructs a generator, which would make the
    // no-FFmpeg assertion below vacuous.
    let enabled_source = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:1}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}, video: {batchSize: 1, width: 64, height: 48, audio: {channels: 1, sample_rate: 44.1}}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    // The accepted overlay branch starts without an authored batch size. Its
    // `--video-audio-sample-rate` shaping flag would implicitly enable batch 1
    // and require FFmpeg. An explicit CLI `--video-batch-size 0` suppresses
    // that implicit batch in both native and oracle behavior: the implicit fill
    // applies only where no batch size was named, and the CLI names one. This
    // keeps the accepted run independent of host FFmpeg while proving Hz
    // normalization reaches config validation as kHz; enabled-dataset admission
    // is proven by the `config validate` loop above.
    let disabled_source = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:1}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}, video: {width: 64, height: 48, audio: {channels: 1, sample_rate: 44.1}}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for (_, khz, valid) in [
        (8000, 8.0, true),
        (96000, 96.0, true),
        (7999, 7.999, false),
        (96001, 96.001, false),
    ] {
        let body = enabled_source.replace("sample_rate: 44.1", &format!("sample_rate: {khz}"));
        let (_dir, path) = write_config("video-rate.yaml", &body);
        let output = validate(&path);
        assert_eq!(
            output.status.code(),
            Some(if valid { 0 } else { 1 }),
            "{output:?}"
        );
        if valid {
            continue;
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("[8, 96] kHz"), "{stderr}");
        assert!(stderr.contains(&format!("got {khz}")), "{stderr}");
    }

    // The CLI overlay owns Hz normalization and config values are already kHz,
    // so both accepted and refused Hz edges go through the real
    // `--video-audio-sample-rate` overlay with a dry-run clock, which contacts
    // no endpoint. A refused edge runs against the enabled subtable, so the
    // refusal has to land before generator construction — the no-FFmpeg
    // assertion is what proves it did.
    for (hz, khz, valid) in [
        (8000, 8.0, true),
        (96000, 96.0, true),
        (7999, 7.999, false),
        (96001, 96.001, false),
    ] {
        let source = if valid {
            disabled_source
        } else {
            enabled_source
        };
        let (dir, path) = write_config("video-rate.yaml", source);
        let artifacts = dir.path().join("artifacts");
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["profile", "--config"])
            .arg(&path)
            .args(["--dry-run", "--dry-run-clock", "sim"])
            .arg("--video-audio-sample-rate")
            .arg(hz.to_string())
            .arg("--output-artifact-dir")
            .arg(&artifacts);
        if valid {
            // A video-audio shaping flag otherwise materializes an implicit
            // batch of 1 on this unbatched authored subtable. Explicit CLI zero
            // keeps accepted synthesis disabled without relying on FFmpeg.
            command.args(["--video-batch-size", "0"]);
        }
        let output = command
            .output()
            .expect("run profile with a video-audio sample rate");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        if valid {
            assert!(
                output.status.success(),
                "{hz} Hz must be admitted by the shared guard; status={};\nstdout:\n{stdout}\nstderr:\n{stderr}",
                output.status
            );
            let resolved = resolved_input_config(&artifacts);
            assert_eq!(
                resolved["datasets"][0]["video"]["batch_size"].as_u64(),
                Some(0),
                "accepted synthesis must stay disabled without FFmpeg: {resolved}"
            );
            assert_eq!(
                resolved["datasets"][0]["video"]["audio"]["sample_rate"].as_f64(),
                Some(khz),
                "{hz} Hz must reach config validation as {khz} kHz: {resolved}"
            );
            continue;
        }
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        // The static config guard (not the later lowering guard) must fire and
        // name the normalized kHz value the user's Hz input resolved to.
        assert!(
            stderr
                .contains("dataset.video.audio.sample_rate must be a finite value in [8, 96] kHz"),
            "{stderr}"
        );
        assert!(stderr.contains(&format!("got {khz}")), "{stderr}");
        // The generator spells it "FFmpeg"; compare case-insensitively so this
        // can actually fail if generator construction was reached.
        assert!(!stderr.to_ascii_lowercase().contains("ffmpeg"), "{stderr}");
        assert!(!stderr.contains("Connection refused"), "{stderr}");
        assert!(
            !artifacts.exists(),
            "refusal must precede artifact preparation"
        );
    }
}

#[test]
fn graph_fixed_schedule_offsets_and_ramps_are_public_validation_refusals() {
    for (field, value, expected) in [
        ("start_offset", "5", "start_offset/end_offset"),
        ("end_offset", "5", "start_offset/end_offset"),
        (
            "concurrency_ramp",
            "{duration: 5.0, strategy: linear}",
            "do not accept ramps",
        ),
        (
            "prefill_ramp",
            "{duration: 5.0, strategy: linear}",
            "do not accept ramps",
        ),
        (
            "rate_ramp",
            "{duration: 5.0, strategy: linear}",
            "do not accept ramps",
        ),
    ] {
        let body = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{url: http://127.0.0.1:9, streaming: true}}\n  dataset: {{type: file, format: weka_trace, path: /unopened-trace.jsonl}}\n  phases:\n    type: fixed_schedule\n    requests: 2\n    auto_offset: false\n    {field}: {value}\n"
        );
        let (_directory, path) = write_config("graph-fixed.yaml", &body);
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{stderr}");
        assert!(!stderr.contains("No such file"), "{stderr}");
    }
}

#[test]
fn poisson_prefill_ramp_requires_a_target_through_config_validate() {
    for targeted in [false, true] {
        let target = if targeted {
            "    prefillConcurrency: 1\n"
        } else {
            ""
        };
        let body = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n    name: profiling\n    type: poisson\n    rate: 5\n    concurrency: 2\n    requests: 1\n{target}    prefillRamp: 5s\n"
        );
        let (_directory, path) = write_config("poisson-prefill-ramp.yaml", &body);
        let output = validate(&path);
        assert_eq!(
            output.status.code(),
            Some(if targeted { 0 } else { 1 }),
            "{output:?}"
        );
        if targeted {
            assert!(String::from_utf8_lossy(&output.stdout).contains("Configuration valid"));
        } else {
            assert!(
                String::from_utf8_lossy(&output.stderr)
                    .contains("Phase 'profiling': prefill_ramp requires prefill_concurrency"),
                "{output:?}"
            );
        }
    }
}

#[test]
fn expand_modes_share_the_validator_base_cross_field_refusal() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {name: profiling, type: concurrency, concurrency: 4, requests: 2, prefillConcurrency: 8}\nsweep:\n  type: grid\n  parameters: {phases.profiling.concurrency: [8, 16]}\n";
    let (_dir, path) = write_config("base-cross-field.yaml", source);
    let expected = "prefill_concurrency (8) cannot exceed concurrency (4)";
    let validation = validate(&path);
    assert_eq!(validation.status.code(), Some(1), "{validation:?}");
    let diagnostic = String::from_utf8_lossy(&validation.stderr);
    assert!(
        diagnostic.contains("analyze Config-v2 YAML"),
        "{diagnostic}"
    );
    assert!(diagnostic.contains(expected), "{diagnostic}");
    for extra in [
        &[][..],
        &["--full"][..],
        &["--index", "0"][..],
        &["--format", "json"][..],
    ] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", "expand"])
        .arg(&path)
        .args(extra)
        .output()
        .expect("run base-refusing expansion");
        assert_eq!(output.status.code(), Some(1), "{extra:?}: {output:?}");
        let diagnostic = String::from_utf8_lossy(&output.stderr);
        assert!(
            diagnostic.contains("analyze Config-v2 YAML"),
            "{diagnostic}"
        );
        assert!(diagnostic.contains(expected), "{diagnostic}");
        assert!(output.stdout.is_empty(), "refusal must not emit a preview");
    }
}

/// A sweep-free document has exactly one coordinate, so materializing it is the
/// only stage that can refuse the document: the base-analysis step is skipped
/// when there is no sweep. The refusal therefore carries the same
/// `analyze Config-v2 YAML <path>` stage label `config validate` reports for
/// the document, so both commands name the same stage and file.
#[test]
fn fixed_schedule_prefill_ramp_refusal_names_the_unsupported_ramp_not_a_missing_target() {
    let directory = tempfile::tempdir().expect("create fixed ramp fixture");
    let trace = directory.path().join("trace.jsonl");
    std::fs::write(
        &trace,
        "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20,\"output_length\":2}\n",
    )
    .expect("write timestamped trace");
    for targeted in [false, true] {
        let target = if targeted {
            "    prefill_concurrency: 1\n"
        } else {
            ""
        };
        let body = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{type: file, path: {}, format: mooncake_trace}}\n  phases:\n    type: fixed_schedule\n    requests: 1\n{target}    prefill_ramp: {{duration: 5.0, strategy: linear}}\n",
            trace.display()
        );
        let path = directory
            .path()
            .join(format!("fixed_schedule-{targeted}.yaml"));
        std::fs::write(&path, body).expect("write ramp config");
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("fixed_schedule phases do not accept prefill_ramp"),
            "{stderr}"
        );
        assert!(
            !stderr.contains("prefill_ramp requires prefill_concurrency"),
            "{stderr}"
        );
    }
}

/// `timing_mode` selects no execution path — the engine projects the phase into
/// `PhaseSpec` with an exhaustive typed conversion that has no timing-mode field
/// (the workloads crate's execution input) — so an `agentic_replay`-stamped
/// phase keeps its authored kind. A targeted prefill ramp on it runs, and only
/// the orphan ramp is refused.
#[test]
fn agentic_replay_timing_keeps_the_orphan_prefill_ramp_rule() {
    let directory = tempfile::tempdir().expect("create replay ramp fixture");
    for targeted in [false, true] {
        let target = if targeted {
            "    prefill_concurrency: 1\n"
        } else {
            ""
        };
        let body = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n    type: concurrency\n    concurrency: 2\n    requests: 1\n    timing_mode: agentic_replay\n{target}    prefill_ramp: {{duration: 5.0, strategy: linear}}\n"
        );
        let path = directory
            .path()
            .join(format!("agentic_replay-{targeted}.yaml"));
        std::fs::write(&path, body).expect("write ramp config");
        let output = validate(&path);
        assert_eq!(
            output.status.code(),
            Some(if targeted { 0 } else { 1 }),
            "{output:?}"
        );
        if targeted {
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("Configuration valid"),
                "{output:?}"
            );
        } else {
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("Phase 'profiling': prefill_ramp requires prefill_concurrency"),
                "{stderr}"
            );
            assert!(
                !stderr.contains("agentic_replay phases do not accept prefill_ramp"),
                "{stderr}"
            );
        }
    }
}

#[test]
fn no_sweep_expand_refuses_through_sole_coordinate_materialization() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 4, requests: 2, prefillConcurrency: 8}\n";
    let (_dir, path) = write_config("no-sweep-cross-field.yaml", source);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "expand"])
    .arg(&path)
    .output()
    .expect("run no-sweep materialization refusal");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let diagnostic = String::from_utf8_lossy(&output.stderr);
    assert!(
        diagnostic.contains("prefill_concurrency (8) cannot exceed concurrency (4)"),
        "{diagnostic}"
    );
    assert!(
        diagnostic.contains(&format!("analyze Config-v2 YAML {}", path.display())),
        "{diagnostic}"
    );
    assert!(output.stdout.is_empty());
}

#[test]
fn literal_full_pass_session_stop_validates() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: org/model\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}, sampling: sequential}\n  phases: {type: concurrency, sessions: 'all', concurrency: 1}\n";
    let (_dir, path) = write_config("full-pass.yaml", source);
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains(&format!("Configuration valid: {}", path.display())),
        "{output:?}"
    );
}

#[test]
fn lax_numeric_session_stops_validate_and_invalid_counts_are_refused() {
    for (index, sessions) in ["\"10\"", "10.0", "true"].into_iter().enumerate() {
        let source = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: org/model\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: synthetic, prompts: {{isl: 8, osl: 4}}, sampling: sequential}}\n  phases: {{type: concurrency, sessions: {sessions}, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config(&format!("lax-sessions-{index}.yaml"), &source);
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(0), "{sessions}: {output:?}");
    }
    for (index, (sessions, expected)) in [
        ("0.0", "phase count must be >= 1"),
        ("-1", "phase count must be >= 1"),
        ("2.5", "sessions must be an integer >= 1 or \"all\""),
        ("'some'", "sessions must be an integer >= 1 or \"all\""),
        ("'ALL'", "sessions must be an integer >= 1 or \"all\""),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: org/model\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: synthetic, prompts: {{isl: 8, osl: 4}}, sampling: sequential}}\n  phases: {{type: concurrency, sessions: {sessions}, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config(&format!("invalid-sessions-{index}.yaml"), &source);
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(1), "{sessions}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "{sessions}: {output:?}"
        );
    }
}

#[test]
fn omitted_schema_version_validates_but_an_authored_unsupported_version_does_not() {
    let source = "benchmark:\n  model: org/model\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("default-version.yaml", source);
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains(&format!("Configuration valid: {}", path.display())),
        "{output:?}"
    );

    std::fs::write(&path, format!("schemaVersion: \"1.0\"\n{source}"))
        .expect("write unsupported version");
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("Config-v2 requires schemaVersion: \"2.0\""),
        "{output:?}"
    );
}

#[test]
fn prepared_corpus_url_public_authoring_is_optional_and_strict() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("corpus.yaml", base);
    let expand = || {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "config",
            "expand",
            path.to_str().unwrap(),
            "--full",
            "--format",
            "json",
        ])
        .output()
        .unwrap();
        assert!(output.status.success(), "{output:?}");
        output.stdout
    };
    assert!(validate(&path).status.success());
    let absent = expand();
    let value: serde_json::Value = serde_json::from_slice(&absent).unwrap();
    assert!(
        value["variations"][0]["benchmark"]["runtime"]
            .get("prepared_corpus_base_url")
            .is_none()
    );
    // Both placements and both spellings must route to the same optional wire field.
    for prefix in ["  runtime", "runtime"] {
        for key in ["prepared_corpus_base_url", "preparedCorpusBaseUrl"] {
            let source = format!("{base}{prefix}: {{{key}: http://controller:9700/dataset}}\n");
            std::fs::write(&path, source).unwrap();
            let output = validate(&path);
            assert!(output.status.success(), "{output:?}");
            let expanded: serde_json::Value = serde_json::from_slice(&expand()).unwrap();
            assert_eq!(
                expanded["variations"][0]["benchmark"]["runtime"]["prepared_corpus_base_url"],
                "http://controller:9700/dataset"
            );
        }
    }
    std::fs::write(
        &path,
        format!("{base}  runtime: {{prepared_corpus_base_url: null}}\n"),
    )
    .unwrap();
    let null_expansion = expand();
    let null_value: serde_json::Value = serde_json::from_slice(&null_expansion).unwrap();
    assert_eq!(
        serde_json::to_vec(&null_value["variations"][0]["benchmark"]["runtime"]).unwrap(),
        serde_json::to_vec(&value["variations"][0]["benchmark"]["runtime"]).unwrap(),
        "null must not change runtime wire bytes"
    );
    // Authoring any runtime section retains `runtime.` input provenance, even
    // when its leaves are omitted. Compare whole expansions with that existing
    // section present rather than erasing the author's provenance.
    std::fs::write(&path, format!("{base}  runtime: {{}}\n")).unwrap();
    assert_eq!(
        expand(),
        null_expansion,
        "null must act like an omitted leaf"
    );
    for value in [
        "42",
        "true",
        "[]",
        "{}",
        "https://controller:9700/dataset",
        "http://user:secret@controller:9700/dataset",
        "http://controller/dataset",
        "http://controller:0/dataset",
        "http://controller:9700/other",
        "http://controller:9700/dataset?query",
    ] {
        std::fs::write(
            &path,
            format!("{base}  runtime: {{prepared_corpus_base_url: {value}}}\n"),
        )
        .unwrap();
        let output = validate(&path);
        assert!(!output.status.success(), "accepted {value}: {output:?}");
    }
    std::fs::write(
        &path,
        format!("{base}  runtime: {{prepared_corpus_base_urll: x}}\n"),
    )
    .unwrap();
    assert!(!validate(&path).status.success());
}

#[test]
fn config_v2_parity_scenario_sweep_fails_before_execution() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  scenario: inferencex-agentx-mvp\n  endpoint: {type: chat, url: http://localhost:8000}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {name: profiling, type: concurrency, requests: 1, concurrency: 1}\nsweep:\n  type: grid\n  parameters: {concurrency: [1, 2]}\n";
    let (_dir, path) = write_config("scenario-sweep.yaml", source);
    let output = validate(&path);
    assert!(!output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("scenario does not support parameter sweeps"),
        "{output:?}"
    );
    // The scenario also derives graph-replay controls; an override of the
    // sweep lock does not waive the independent dataset-kind requirement.
    let override_source = source.replace(
        "dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}",
        "dataset: {type: public, dataset: semianalysis_cc_traces_weka_062126}",
    );
    assert_ne!(override_source, source);
    std::fs::write(&path, override_source).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--config",
        path.to_str().unwrap(),
        "--unsafe-override",
        "--show-env",
    ])
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "CLI override must win before sweep rejection: {output:?}"
    );
}

/// File-authored topology failures remain runtime validation errors on both
/// public consumers; the upper endpoint validates without starting workers.
#[test]
fn worker_group_bounds_reach_config_validate_and_profile() {
    if crate::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::worker_group_bounds_reach_config_validate_and_profile"
        ),
        &[],
    ) {
        return;
    }
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for key in ["worker_groups", "workerGroups"] {
        for section in ["runtime", "  runtime"] {
            for (count, fragment) in [
                (0, Some("runtime.worker_groups must be >= 1 (got 0)")),
                (1, None),
                (1024, None),
                (
                    1025,
                    Some("runtime.worker_groups must be <= 1024 (got 1025)"),
                ),
                (
                    2048,
                    Some("runtime.worker_groups must be <= 1024 (got 2048)"),
                ),
            ] {
                let source = format!("{base}{section}: {{{key}: {count}}}\n");
                let (_dir, path) = write_config("worker-groups.yaml", &source);
                let outputs = [
                    validate(&path),
                    Command::new(crate::native_executable::binary(env!(
                        "CARGO_BIN_EXE_aiperf"
                    )))
                    .args(["profile", "--config", path.to_str().unwrap(), "--show-env"])
                    .output()
                    .expect("run profile planning without execution"),
                ];
                for output in outputs {
                    assert_eq!(
                        output.status.code(),
                        Some(if fragment.is_some() { 1 } else { 0 }),
                        "{source}\n{output:?}"
                    );
                    if let Some(fragment) = fragment {
                        let stderr = String::from_utf8_lossy(&output.stderr);
                        assert!(stderr.contains(fragment), "{source}\n{output:?}");
                        if count > 1024 {
                            assert!(
                                stderr.contains(
                                    "1024 is the largest worker-group topology AIPerf supports"
                                ),
                                "{stderr}"
                            );
                        }
                    }
                }
                if fragment.is_none() {
                    let output = Command::new(crate::native_executable::binary(env!(
                        "CARGO_BIN_EXE_aiperf"
                    )))
                    .args([
                        "profile",
                        "--config",
                        path.to_str().unwrap(),
                        "--show-env",
                        "--worker-groups",
                    ])
                    .arg(count.to_string())
                    .output()
                    .expect("validate accepted worker-group argv endpoints");
                    assert_eq!(output.status.code(), Some(0), "{source}\n{output:?}");
                }
            }
        }
    }
}

#[test]
fn config_v2_parity_authored_numeric_bounds() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000, streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {name: profiling, type: concurrency, requests: 1, concurrency: 1}\n";
    for (old, new, fragment, valid) in [
        (
            "prompts: {isl: 8, osl: 4}",
            "prompts: {isl: 8, osl: 4}, turns: {mean: 0}",
            "turns",
            false,
        ),
        (
            "requests: 1, concurrency: 1",
            "requests: 0, concurrency: 0",
            "must be >= 1",
            false,
        ),
        (
            "requests: 1, concurrency: 1",
            "requests: 1, sessions: 0, concurrency: 1",
            "must be >= 1",
            false,
        ),
        (
            "requests: 1, concurrency: 1",
            "requests: 1, concurrency: 1, prefill_concurrency: 0",
            "must be >= 1",
            false,
        ),
        (
            "type: concurrency, requests: 1, concurrency: 1",
            "type: user_centric, requests: 1, rate: 1, users: 0",
            "must be >= 1",
            false,
        ),
        (
            "  model: mock-model",
            "  model: mock-model\n  network_latency: {ping_interval: 0}",
            "ping",
            false,
        ),
        (
            "  model: mock-model",
            "  model: mock-model\n  network_latency: {mean_ms: -1}",
            "mean",
            false,
        ),
        (
            "concurrency: 1}",
            "concurrency: 1, cancellation: {rate: 150, delay: -1}}",
            "cancellation",
            false,
        ),
        (
            "concurrency: 1}",
            "concurrency: 1, cancellation: {rate: 5, delay: -1}}",
            "cancellation",
            false,
        ),
        (
            "concurrency: 1}",
            "concurrency: 1, cancellation: {rate: 5}}",
            "",
            true,
        ),
        (
            "  model: mock-model",
            "  model: mock-model\n  runtime: {workers: 4, workers_min: 8}",
            "workers_min must be <= workers",
            false,
        ),
        (
            "  phases: {name: profiling",
            "  metrics: {steadyState: {fraction: 0}}\n  phases: {name: profiling",
            "benchmark.metrics.steadyState.fraction must be a finite number in (0, 1]; got 0",
            false,
        ),
        (
            "  phases: {name: profiling",
            "  metrics: {steadyState: {fraction: 1.5}}\n  phases: {name: profiling",
            "benchmark.metrics.steadyState.fraction must be a finite number in (0, 1]; got 1.5",
            false,
        ),
    ] {
        let source = base.replace(old, new);
        assert_ne!(source, base, "fixture replacement must take effect");
        let (_dir, path) = write_config("parity.yaml", &source);
        let output = validate(&path);
        assert_eq!(output.status.success(), valid, "{source}\n{output:?}");
        if !valid {
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(fragment),
                "{output:?}"
            );
        } else {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "config",
                "expand",
                path.to_str().unwrap(),
                "--full",
                "--format",
                "json",
            ])
            .output()
            .unwrap();
            assert!(output.status.success(), "{output:?}");
            let expanded: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(
                expanded["variations"][0]["benchmark"]["phases"][0]["cancellation"]["delay"], 0.0,
                "{expanded}"
            );
        }
    }
}

#[test]
fn empty_audio_choice_lists_fail_config_validation_and_profile_planning() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset:\n    type: synthetic\n    prompts: {isl: 8, osl: 4}\n    audio: AUDIO\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for (field, diagnostic_field) in [
        ("depths", "depths"),
        ("sampleRates", "sampleRates"),
        ("sample_rates", "sampleRates"),
    ] {
        for (case, audio) in [
            ("default-disabled", format!("{{{field}: []}}")),
            ("zero-batch", format!("{{batchSize: 0, {field}: []}}")),
            ("enabled", format!("{{batchSize: 1, {field}: []}}")),
            (
                "enabled-zero-duration",
                format!("{{batchSize: 1, length: {{mean: 0}}, {field}: []}}"),
            ),
        ] {
            let source = base.replace("AUDIO", &audio);
            assert_ne!(source, base, "fixture replacement must take effect");
            let (_dir, path) = write_config("empty-audio-choices.yaml", &source);
            let outputs = [
                validate(&path),
                Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )))
                .args(["profile", "--config", path.to_str().unwrap(), "--show-env"])
                .output()
                .expect("run profile planning without execution"),
            ];
            for output in outputs {
                assert_eq!(output.status.code(), Some(1), "{case} {field}: {output:?}");
                let diagnostic = String::from_utf8_lossy(&output.stderr);
                assert!(
                    diagnostic.contains(&format!("benchmark.dataset.audio.{diagnostic_field}")),
                    "{case} {field}: {diagnostic}"
                );
                assert!(
                    diagnostic.contains("at least one value"),
                    "{case} {field}: {diagnostic}"
                );
            }
        }
    }

    let source = base.replace("AUDIO", "{batchSize: 0, depths: [16], sampleRates: [16.0]}");
    let (_dir, path) = write_config("nonempty-audio-choices.yaml", &source);
    let validation = validate(&path);
    assert!(validation.status.success(), "{validation:?}");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--config", path.to_str().unwrap(), "--show-env"])
    .output()
    .expect("run nonempty profile planning control");
    assert!(output.status.success(), "{output:?}");
}

#[test]
fn config_v2_parity_environment_prompt_and_headers_remain_literal() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000, headers: {X-Prompt: '${PROMPT}'}}\n  dataset:\n    type: synthetic\n    system_prompt: ${PROMPT}\n    prompts: {isl: 8, osl: 4}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("environment.yaml", source);
    for prompt in [
        "You are helpful: answer briefly.",
        "*alias",
        "&anchor",
        "!tag",
        "{injected: mapping}",
        "text # not a comment",
        "line one\nline two",
    ] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "config",
            "expand",
            path.to_str().unwrap(),
            "--full",
            "--format",
            "json",
        ])
        .env("PROMPT", prompt)
        .output()
        .unwrap();
        assert!(output.status.success(), "{prompt:?}: {output:?}");
        let expanded: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let benchmark = &expanded["variations"][0]["benchmark"];
        assert_eq!(
            benchmark["datasets"][0]["system_prompt"], prompt,
            "{expanded}"
        );
        assert_eq!(
            benchmark["endpoint"]["headers"]["X-Prompt"], prompt,
            "{expanded}"
        );
    }
}

#[test]
fn proxy_warning_is_emitted_by_validate_and_suppressed_by_expand() {
    let (_dir, path) = write_config(
        "proxy-sweep.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {url: http://example.invalid:8000, proxy: http://127.0.0.1:3128}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: [{name: profiling, type: concurrency, concurrency: 1, requests: 1}]\nsweep:\n  type: grid\n  parameters: {concurrency: [1, 2, 3]}\n",
    );
    // `config validate` runs static admission: the base run reaches
    // endpoint-profile validation and emits the advisory once, while the
    // coordinates are validated under a silent subscriber, so the warning
    // describes only the base.
    let validated = validate(&path);
    assert_eq!(validated.status.code(), Some(0), "{validated:?}");
    assert_eq!(
        String::from_utf8_lossy(&validated.stderr)
            .matches("benchmark traffic is routed through a proxy")
            .count(),
        1,
        "{validated:?}"
    );
    // `config expand` runs per-coordinate static admission under a silent
    // subscriber, so endpoint-profile validation runs but its advisory is
    // suppressed. `config validate` emits the base-run warning.
    let expanded = expand(&path);
    assert_eq!(expanded.status.code(), Some(0), "{expanded:?}");
    assert_eq!(
        String::from_utf8_lossy(&expanded.stderr)
            .matches("benchmark traffic is routed through a proxy")
            .count(),
        0,
        "{expanded:?}"
    );
}

#[test]
fn finite_sweep_tokenizer_warnings_describe_only_the_base() {
    for (model, sweep, expected_warnings) in [
        (
            "mock-model",
            "type: grid\n  parameters: {model: [mock-model, test]}",
            1,
        ),
        (
            "acme/real-model",
            "type: scenarios\n  runs: [{name: one, benchmark: {model: mock-model}}]",
            0,
        ),
    ] {
        let source = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: {model}\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\nsweep:\n  {sweep}\n"
        );
        let (_dir, path) = write_config("sweep-warnings.yaml", &source);
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr)
                .matches("looks like a placeholder")
                .count(),
            expected_warnings,
            "{output:?}"
        );
    }
}

#[test]
fn scenario_validation_does_not_expand_environment_values_twice() {
    let (_dir, path) = write_config(
        "scenario-env.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: \"${SWEEPVALID_MODEL}\"\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: scenarios\n  runs:\n    - name: one\n      benchmark: {}\n",
    );
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .env("SWEEPVALID_MODEL", "${SWEEPVALID_LITERAL}")
    .env_remove("SWEEPVALID_LITERAL")
    .output()
    .expect("run scenario environment validation");
    for args in [
        vec![
            "config",
            "expand",
            path.to_str().unwrap(),
            "--full",
            "--format",
            "json",
        ],
        vec![
            "profile",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--tokenizer",
            "builtin",
            "--config",
            path.to_str().unwrap(),
        ],
    ] {
        let result = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(&args)
        .env("SWEEPVALID_MODEL", "${SWEEPVALID_LITERAL}")
        .env_remove("SWEEPVALID_LITERAL")
        .current_dir(path.parent().unwrap())
        .output()
        .expect("run single-expansion scenario admission");
        assert_eq!(result.status.code(), Some(0), "{result:?}");
        if args[0] == "config" {
            let expanded: serde_json::Value =
                serde_json::from_slice(&result.stdout).expect("expanded config JSON");
            assert_eq!(
                expanded["variations"][0]["benchmark"]["models"]["items"][0]["name"],
                "${SWEEPVALID_LITERAL}",
                "{expanded}"
            );
        }
    }
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("Configuration valid:"),
        "{output:?}"
    );
}

#[test]
fn finite_sweep_coordinates_are_checked_during_config_validate() {
    for sweep_type in ["grid", "zip"] {
        for (values, is_valid) in [("[1, 0]", false), ("[1, -1]", false), ("[1, 2]", true)] {
            let source = format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: [{{name: profiling, type: gamma, rate: 1, requests: 1, smoothness: 1}}]\nsweep:\n  type: {sweep_type}\n  parameters:\n    smoothness: {values}\n"
            );
            let (dir, path) = write_config("smoothness-sweep.yaml", &source);
            let output = validate(&path);
            assert_eq!(
                output.status.success(),
                is_valid,
                "{sweep_type} {values}: {output:?}"
            );
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert_eq!(
                stdout.contains("Configuration valid:"),
                is_valid,
                "{output:?}"
            );
            assert!(!stdout.contains("deferred until execution:"), "{output:?}");
            if !is_valid {
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(stderr.contains("smoothness"), "{output:?}");
                assert!(stderr.contains("sweep coordinate 1"), "{output:?}");
                assert!(stderr.contains(&path.display().to_string()), "{output:?}");
            }
            let expanded = expand(&path);
            assert_eq!(expanded.status.success(), is_valid, "{expanded:?}");
            if is_valid {
                let preview: serde_json::Value =
                    serde_json::from_slice(&expanded.stdout).expect("expanded JSON");
                assert_eq!(preview["variations"].as_array().unwrap().len(), 2);
            } else {
                assert!(expanded.stdout.is_empty(), "{expanded:?}");
                let stderr = String::from_utf8_lossy(&expanded.stderr);
                assert!(stderr.contains("smoothness"), "{expanded:?}");
                assert!(stderr.contains("sweep coordinate 1"), "{expanded:?}");
                assert!(stderr.contains(&path.display().to_string()), "{expanded:?}");
            }
            assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        }
    }
}

/// The oracle's static sweep models inherit `_SweepBase` / `_GridSweepBase`,
/// so `config validate` accepts and validates `cooldownSeconds`,
/// `iterationOrder`, `sameSeed`, `postProcess`, `recipeName` and `slaFilters`
/// on a grid / zip / scenarios block exactly as it does on a sampling block
/// (`config.py`). `iterationOrder` takes the
/// oracle's case-insensitive `SweepMode` spelling.
#[test]
fn static_sweep_block_controls_are_validated_during_config_validate() {
    let base = |sweep: &str| {
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: [{{name: profiling, type: concurrency, concurrency: 1, requests: 1}}]\nsweep:\n{sweep}"
        )
    };
    let valid = base(
        "  type: grid\n  cooldownSeconds: 1.25\n  iterationOrder: INDEPENDENT\n  sameSeed: true\n  recipeName: authored-pareto\n  slaFilters:\n    - {metricTag: time_to_first_token, stat: p95, op: le, threshold: 100.0}\n  postProcess:\n    handler: pareto_sweep_export\n    params: {}\n    outputFilename: pareto_sweep.json\n  parameters:\n    concurrency: [1, 2]\n",
    );
    let (_dir, path) = write_config("static-controls-valid.yaml", &valid);
    let output = validate(&path);
    assert!(output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout).contains("Configuration valid:"),
        "{output:?}"
    );

    for (sweep, expected) in [
        (
            "  type: grid\n  cooldownSeconds: -1\n  parameters:\n    concurrency: [1, 2]\n",
            "sweep.cooldownSeconds",
        ),
        (
            "  type: zip\n  iterationOrder: sideways\n  parameters:\n    concurrency: [1, 2]\n",
            "sweep iterationOrder must be repeated or independent",
        ),
        (
            "  type: scenarios\n  sameSeed: maybe\n  runs:\n    - name: one\n      benchmark: {}\n",
            "sweep sameSeed must be a boolean",
        ),
        (
            "  type: grid\n  postProcess:\n    handler: pareto_sweep_export\n    params: {}\n    outputFilename: ../escape.json\n  parameters:\n    concurrency: [1, 2]\n",
            "sweep postProcess outputFilename must be filename-only",
        ),
        (
            "  type: grid\n  slaFilters:\n    - {metricTag: time_to_first_token, stat: p95, op: median, threshold: 1.0}\n  parameters:\n    concurrency: [1, 2]\n",
            "sweep SLA filter op is not supported",
        ),
        (
            "  type: grid\n  slaFilters:\n    - {metricTag: \"  \", stat: p95, op: le, threshold: 1.0}\n  parameters:\n    concurrency: [1, 2]\n",
            "sweep SLA filter metricTag must be a non-empty, non-whitespace string",
        ),
        (
            // The oracle's static sweep models inherit `extra="forbid"`, so a
            // misspelled control is a load error rather than a silently
            // ignored typo that leaves the run on the default.
            "  type: grid\n  iterationOrderr: independent\n  parameters:\n    concurrency: [1, 2]\n",
            "grid sweep: unknown field \"iterationOrderr\"",
        ),
        (
            "  type: scenarios\n  cooldownSecond: 1\n  runs:\n    - name: one\n      benchmark: {}\n",
            "scenarios sweep: unknown field \"cooldownSecond\"",
        ),
    ] {
        let (_dir, path) = write_config("static-controls-invalid.yaml", &base(sweep));
        let output = validate(&path);
        assert!(!output.status.success(), "{sweep}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{sweep}: {output:?}");
    }

    // The oracle's `SLAFilter` resolves no metric catalog and defaults an
    // omitted `stat` to `p95` (`adaptive.py`), so
    // a static sweep's filters are accepted on those terms. The catalog check
    // belongs to `adaptive_search`, where a filter steers the planner.
    for sweep in [
        "  type: grid\n  slaFilters:\n    - {metricTag: a_tag_no_catalog_entry_has, stat: p95, op: le, threshold: 1.0}\n  parameters:\n    concurrency: [1, 2]\n",
        "  type: grid\n  slaFilters:\n    - {metricTag: time_to_first_token, op: le, threshold: 1.0}\n  parameters:\n    concurrency: [1, 2]\n",
        "  type: zip\n  slaFilters:\n    - {metricTag: a_tag_no_catalog_entry_has, op: ge, threshold: 1.0}\n  parameters:\n    concurrency: [1, 2]\n",
    ] {
        let (_dir, path) = write_config("static-controls-sla.yaml", &base(sweep));
        let output = validate(&path);
        assert!(output.status.success(), "{sweep}: {output:?}");
    }
}

#[test]
fn scenario_coordinates_are_checked_during_config_validate() {
    for (smoothness, is_valid) in [(0, false), (2, true)] {
        let source = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: [{{name: profiling, type: gamma, rate: 1, requests: 1, smoothness: 1}}]\nsweep:\n  type: scenarios\n  runs:\n    - name: good\n      benchmark: {{model: good}}\n    - name: candidate\n      benchmark:\n        phases: [{{name: profiling, type: gamma, rate: 1, requests: 1, smoothness: {smoothness}}}]\n"
        );
        let (dir, path) = write_config("scenario-sweep.yaml", &source);
        let output = validate(&path);
        assert_eq!(output.status.success(), is_valid, "{output:?}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).contains("Configuration valid:"),
            is_valid,
            "{output:?}"
        );
        if !is_valid {
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("smoothness"),
                "{output:?}"
            );
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

#[test]
fn gamma_smoothness_must_be_positive_at_config_and_profile_boundaries() {
    for (smoothness, is_valid) in [
        ("0", false),
        ("-1", false),
        ("0.0000000000000001", true),
        ("2", true),
        ("null", true),
        ("omitted", true),
    ] {
        let source = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: gamma, rate: 5, requests: 2, smoothness: {smoothness}}}\n"
        );
        let source = if smoothness == "omitted" {
            source.replace(", smoothness: omitted", "")
        } else {
            source
        };
        let (dir, path) = write_config("gamma.yaml", &source);
        let output = validate(&path);
        assert_eq!(
            output.status.success(),
            is_valid,
            "{smoothness}: {output:?}"
        );
        if !is_valid {
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("smoothness"),
                "{output:?}"
            );
        }
        let artifacts = dir.path().join("artifacts");
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--config",
            &path.to_string_lossy(),
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--tokenizer",
            "builtin",
            "--output-artifact-dir",
            &artifacts.to_string_lossy(),
        ])
        .output()
        .expect("run profile");
        assert_eq!(
            output.status.success(),
            is_valid,
            "{smoothness}: {output:?}"
        );
        if !is_valid {
            assert!(
                String::from_utf8_lossy(&output.stderr).contains("smoothness"),
                "{output:?}"
            );
            assert!(!artifacts.exists(), "invalid shape created artifacts");
        }
    }
}

#[test]
fn authored_gamma_smoothness_is_validated_before_phase_overrides() {
    let mut failures = Vec::new();
    for warmup in [false, true] {
        for smoothness in ["0", "-1", "2"] {
            let phase = format!(
                "{{name: profiling, kind: profiling, type: gamma, rate: 5, requests: 2, smoothness: {smoothness}}}"
            );
            let phases = if warmup {
                format!(
                    "[{{name: warmup, kind: warmup, type: gamma, rate: 5, requests: 2, smoothness: {smoothness}}}, {{name: profiling, kind: profiling, type: gamma, rate: 5, requests: 2, smoothness: 2}}]"
                )
            } else {
                format!("[{phase}]")
            };
            let source = format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {phases}\n"
            );
            let (dir, path) = write_config("gamma-overrides.yaml", &source);
            let series = dir.path().join("series.json");
            std::fs::write(&series, r#"[{"time_s":0,"qps":5},{"time_s":1,"qps":9}]"#)
                .expect("write series");
            let overrides = if warmup {
                vec![
                    vec!["--warmup-arrival-pattern", "gamma"],
                    vec![
                        "--warmup-request-rate",
                        "10",
                        "--warmup-arrival-pattern",
                        "gamma",
                    ],
                ]
            } else {
                vec![
                    vec!["--arrival-pattern", "poisson"],
                    vec!["--arrival-pattern", "constant"],
                    vec!["--arrival-pattern", "concurrency_burst"],
                    vec!["--request-rate", "7", "--arrival-pattern", "poisson"],
                    vec![
                        "--request-rate-series",
                        series.to_str().expect("series path"),
                    ],
                ]
            };
            for (index, extra) in overrides.iter().enumerate() {
                let artifacts = dir.path().join(format!("artifacts-{index}"));
                let output = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )))
                .args([
                    "profile",
                    "--config",
                    &path.to_string_lossy(),
                    "--dry-run",
                    "--dry-run-clock",
                    "sim",
                    "--tokenizer",
                    "builtin",
                    "--output-artifact-dir",
                    &artifacts.to_string_lossy(),
                ])
                .args(extra)
                .output()
                .expect("run overridden profile");
                let valid_result = if smoothness == "2" {
                    output.status.success()
                } else {
                    !output.status.success()
                        && String::from_utf8_lossy(&output.stderr)
                            .contains("smoothness must be finite and greater than 0")
                        && !artifacts.exists()
                };
                if !valid_result {
                    failures.push(format!(
                        "warmup={warmup} smoothness={smoothness} flags={extra:?}: {output:?}"
                    ));
                }
            }
            if !warmup && smoothness != "2" {
                let artifacts = dir.path().join("fixed-artifacts");
                let output = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )))
                .args([
                    "profile",
                    "--config",
                    &path.to_string_lossy(),
                    "--fixed-schedule",
                    "--dry-run",
                    "--tokenizer",
                    "builtin",
                    "--output-artifact-dir",
                    &artifacts.to_string_lossy(),
                ])
                .output()
                .expect("run fixed override");
                if output.status.success()
                    || !String::from_utf8_lossy(&output.stderr)
                        .contains("smoothness must be finite and greater than 0")
                    || artifacts.exists()
                {
                    failures.push(format!(
                        "smoothness={smoothness} fixed-schedule: {output:?}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn gamma_smoothness_cli_overrides_reject_nonpositive_values() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: gamma, rate: 5, requests: 2, smoothness: 2}\n";
    let (_dir, path) = write_config("gamma.yaml", source);
    for flag in ["--arrival-smoothness", "--vllm-burstiness"] {
        for smoothness in ["0", "-1", "NaN", "inf"] {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--config",
                &path.to_string_lossy(),
                "--dry-run",
                &format!("{flag}={smoothness}"),
            ])
            .output()
            .expect("run profile");
            assert!(!output.status.success(), "{flag}={smoothness}: {output:?}");
            let expected = if matches!(smoothness, "NaN" | "inf") {
                "requires a finite number"
            } else {
                "smoothness must be finite and greater than 0"
            };
            assert!(
                String::from_utf8_lossy(&output.stderr).contains(expected),
                "{output:?}"
            );
        }
    }
}

#[test]
fn clean_config_reports_pythons_success_sentence() {
    let source = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for (name, prefix) in [("clean.yaml", ""), ("clean-bom.yaml", "\u{feff}")] {
        let (_dir, path) = write_config(name, &format!("{prefix}{source}"));
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(0), "{out:?}");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            stdout.contains(&format!("Configuration valid: {}", path.display())),
            "{stdout}"
        );
    }
}

#[test]
fn native_config_commands_reject_aliases_at_the_yaml_boundary() {
    let source = "schemaVersion: \"2.0\"\nvariables:\n  defaults: &defaults [one, two]\n  copy: *defaults\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for (name, separator, prefix) in [
        ("alias.yaml", "\n", ""),
        ("alias-cr.yaml", "\r", ""),
        ("alias-nel.yaml", "\u{85}", ""),
        ("alias-ls.yaml", "\u{2028}", ""),
        ("alias-ps.yaml", "\u{2029}", ""),
        ("alias-bom.yaml", "\n", "\u{feff}"),
    ] {
        let body = format!(
            "{prefix}# comment{separator}{}",
            source.replace('\n', separator)
        );
        let (_dir, path) = write_config(name, &body);
        for command in ["validate", "expand"] {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(["config", command, &path.to_string_lossy()])
            .output()
            .expect("run native config command");
            assert_eq!(output.status.code(), Some(1), "{command}: {output:?}");
            assert!(output.stdout.is_empty(), "{command}: {output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr
                    .contains("Config-v2 YAML aliases to mappings or sequences are not supported"),
                "{command}: {stderr}"
            );
        }
    }
}

#[test]
fn native_config_commands_reject_multiline_flow_aliases_before_expansion() {
    let source = "schemaVersion: \"2.0\"\nvariables: [\"hello\n  world\", &a [x], *a]\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("multiline-flow-alias.yaml", source);
    for command in ["validate", "expand"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", command, &path.to_string_lossy()])
        .output()
        .expect("run native config command");
        assert_eq!(output.status.code(), Some(1), "{command}: {output:?}");
        assert!(output.stdout.is_empty(), "{command}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("Config-v2 YAML aliases to mappings or sequences are not supported"),
            "{command}: {stderr}"
        );
    }
}

#[test]
fn native_config_accepts_scalar_anchor_aliases() {
    // Oracle: `_StrictSafeLoader` resolves scalar anchors/aliases and
    // `_detect_cycles_or_depth` only tracks container identity, so a scalar
    // alias reaches the config with the anchored value.
    let source = "schemaVersion: \"2.0\"\nvariables:\n  model_name: &m m\nbenchmark:\n  model: *m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("scalar-alias.yaml", source);
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains(&format!("Configuration valid: {}", path.display())),
        "{output:?}"
    );
    let expanded = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--full",
        "--format",
        "json",
    ])
    .output()
    .expect("run native config expand");
    assert_eq!(expanded.status.code(), Some(0), "{expanded:?}");
    let expanded: serde_json::Value = serde_json::from_slice(&expanded.stdout).expect("json");
    assert_eq!(
        expanded["variations"][0]["benchmark"]["models"]["items"][0]["name"], "m",
        "{expanded}"
    );
}

#[test]
fn native_config_accepts_multiline_quoted_anchor_text() {
    let source = "schemaVersion: \"2.0\"\nvariables:\n  note: \"first line\n    &value\"\n  quoted: \"&value\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("multiline-quoted-literal.yaml", source);
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stdout)
            .contains(&format!("Configuration valid: {}", path.display())),
        "{output:?}"
    );
}

#[test]
fn native_expand_resolves_oracle_named_list_and_variable_dependencies() {
    let (_dir, path) = write_config(
        "named-list.yaml",
        include_str!("../../fixtures/config_named_list_cross_refs.yaml"),
    );
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--full",
        "--format",
        "json",
    ])
    .output()
    .expect("run native config expand");
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("decode native expand JSON");
    let benchmark = &expanded["variations"][0]["benchmark"];
    assert_eq!(benchmark["models"]["items"][0]["name"], "mock-10");
    assert_eq!(benchmark["datasets"][0]["prompts"]["isl"]["value"], 8.0);
    assert_eq!(benchmark["phases"][0]["rate"], 5.0);
}

/// Run `aiperf config expand --format json` over `body` and decode the
/// variation list.
fn expand_variations(name: &str, body: &str) -> serde_json::Value {
    let output = expand_output(name, body);
    assert_eq!(
        output.status.code(),
        Some(0),
        "expand failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("decode native expand JSON")
}

/// Run `aiperf config expand --full --format json` over `body` and return the
/// raw process output, for refusals.
fn expand_output(name: &str, body: &str) -> Output {
    let (_dir, path) = write_config(name, body);
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--full",
        "--format",
        "json",
    ])
    .output()
    .expect("run native config expand")
}

/// The single-dict `phases:` form is used throughout: the pinned oracle's
/// own `config expand` dies on it (its raw expansion writes a `profiling:`
/// sub-dict its per-variation validation forbids), so the list form is the
/// only shape both implementations can execute.
fn sweep_doc(sweep: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      requests: 1\n{sweep}"
    )
}

/// Grid and zip variation labels are the oracle's `", "`-joined
/// `{path}={value}` pairs (`_expand_grid_sweep` / `_expand_zip_sweep` at
/// ai-dynamo/aiperf @ 62510dc2b), and the cross-product shape is row-major
/// over lexically sorted resolved paths with the last axis varying fastest.
/// The separator is not cosmetic: the label is the `{label}` input of the
/// `{root}:variation:{label}:trial:{trial}` trial-seed material.
#[test]
fn grid_and_zip_labels_and_cross_product_match_the_oracle() {
    let grid = expand_variations(
        "grid-two-axis.yaml",
        &sweep_doc(
            "sweep:\n  type: grid\n  parameters:\n    phases.profiling.requests: [3, 5]\n    phases.profiling.concurrency: [1, 2]\n",
        ),
    );
    let labels = grid["variations"]
        .as_array()
        .expect("variations array")
        .iter()
        .map(|variation| variation["label"].as_str().expect("label").to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        labels,
        vec![
            "phases.profiling.concurrency=1, phases.profiling.requests=3",
            "phases.profiling.concurrency=1, phases.profiling.requests=5",
            "phases.profiling.concurrency=2, phases.profiling.requests=3",
            "phases.profiling.concurrency=2, phases.profiling.requests=5",
        ]
    );

    let zip = expand_variations(
        "zip-two-axis.yaml",
        &sweep_doc(
            "sweep:\n  type: zip\n  parameters:\n    phases.profiling.concurrency: [1, 2]\n    phases.profiling.requests: [3, 5]\n",
        ),
    );
    let zip_labels = zip["variations"]
        .as_array()
        .expect("variations array")
        .iter()
        .map(|variation| variation["label"].as_str().expect("label").to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        zip_labels,
        vec![
            "phases.profiling.concurrency=1, phases.profiling.requests=3",
            "phases.profiling.concurrency=2, phases.profiling.requests=5",
        ]
    );
    // Zip pairs lockstep, so it is order-immune to the axis sort; the
    // directory names keep the oracle's `__`-joined `{leaf}_{value}` form.
    let dir_names = zip["variations"]
        .as_array()
        .expect("variations array")
        .iter()
        .map(|variation| variation["dir_name"].as_str().expect("dir_name").to_owned())
        .collect::<Vec<_>>();
    assert_eq!(
        dir_names,
        vec!["concurrency_1__requests_3", "concurrency_2__requests_5"]
    );
}

/// An unnamed scenario run's positional label is the oracle's unpadded
/// `scenario_{idx}` (`_expand_scenario_sweep` at ai-dynamo/aiperf @
/// 62510dc2b), not a zero-padded spelling. For a run whose overrides are
/// nested the label is also the artifact directory name.
#[test]
fn scenario_positional_label_is_unpadded() {
    let expanded = expand_variations(
        "scenario-unnamed.yaml",
        &sweep_doc(
            "sweep:\n  type: scenarios\n  runs:\n    - benchmark:\n        phases: {type: concurrency, concurrency: 1, requests: 1}\n    - benchmark:\n        phases: {type: concurrency, concurrency: 2, requests: 1}\n",
        ),
    );
    let entries = expanded["variations"].as_array().expect("variations array");
    let labels = entries
        .iter()
        .map(|variation| variation["label"].as_str().expect("label").to_owned())
        .collect::<Vec<_>>();
    assert_eq!(labels, vec!["scenario_0", "scenario_1"]);
    let dir_names = entries
        .iter()
        .map(|variation| variation["dir_name"].as_str().expect("dir_name").to_owned())
        .collect::<Vec<_>>();
    assert_eq!(dir_names, vec!["scenario_0", "scenario_1"]);
}

/// A scenario run may author the singular `benchmark.dataset:` shorthand even
/// when the base authors `datasets:`. The oracle rewrites the run onto the
/// plural form and inherits the base's single dataset name
/// (`_normalize_scenario_dataset_form` at ai-dynamo/aiperf @ 62510dc2b); a
/// straight merge would leave both keys and fail the dataset XOR.
#[test]
fn scenario_singular_dataset_is_rewritten_onto_the_plural_form() {
    let expanded = expand_variations(
        "scenario-singular-dataset.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  datasets:\n    - name: main\n      type: synthetic\n      prompts: {isl: 8, osl: 4}\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      requests: 1\nsweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark:\n        dataset:\n          type: synthetic\n          prompts: {isl: 4, osl: 4}\n",
    );
    let variation = &expanded["variations"][0];
    assert_eq!(variation["label"], "small");
    let benchmark = &variation["benchmark"];
    assert!(
        benchmark.get("dataset").is_none(),
        "the singular key must not survive the merge: {benchmark}"
    );
    assert_eq!(benchmark["datasets"][0]["type"], "synthetic");
    assert_eq!(benchmark["datasets"][0]["prompts"]["isl"]["value"], 4.0);
    // The variation values record the post-normalization override subtree,
    // including the inherited dataset name (the resolved typed body carries no
    // `name` for a synthetic dataset, so this is where the rewrite is visible).
    assert_eq!(
        variation["values"]["benchmark"]["datasets"][0]["name"],
        "main"
    );
}

/// A singular scenario `dataset:` against a base with several datasets has no
/// name to inherit, so it is refused with the oracle's Python-`repr` name list
/// rather than silently binding the first dataset.
#[test]
fn scenario_singular_dataset_refuses_a_multi_dataset_base() {
    let output = expand_output(
        "scenario-singular-multi-base.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  datasets:\n    - name: main\n      type: synthetic\n      prompts: {isl: 8, osl: 4}\n    - name: extra\n      type: synthetic\n      prompts: {isl: 6, osl: 4}\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      requests: 1\nsweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark:\n        dataset:\n          type: synthetic\n          prompts: {isl: 4, osl: 4}\n",
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "the multi-dataset base must be refused"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            "scenario uses singular 'benchmark.dataset:' against a base with multiple datasets \
             (['main', 'extra']); add 'name:' to disambiguate."
        ),
        "unexpected refusal: {stderr}"
    );
}

/// A scenario run that authors both `dataset:` and `datasets:` is refused with
/// the oracle's `DATASET_VS_DATASETS_MSG`.
#[test]
fn scenario_dataset_and_datasets_together_are_refused() {
    let output = expand_output(
        "scenario-dataset-xor.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      requests: 1\nsweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark:\n        dataset: {type: synthetic, prompts: {isl: 4, osl: 4}}\n        datasets:\n          - name: main\n            type: synthetic\n            prompts: {isl: 4, osl: 4}\n",
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "dataset + datasets must be refused"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(
            "'dataset' cannot be used with 'datasets'. Use 'dataset' for a single dataset or \
             'datasets' for multiple named datasets."
        ),
        "unexpected refusal: {stderr}"
    );
}

/// When the base authors the singular `dataset:` shorthand with its own
/// `name:`, the oracle's `{"name": "default", **base_dataset}` spread lets the
/// authored name win, so an unnamed scenario dataset inherits it rather than
/// the `default` fallback.
#[test]
fn scenario_singular_dataset_inherits_the_base_authored_name() {
    let expanded = expand_variations(
        "scenario-singular-base-named.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000}\n  dataset:\n    name: main\n    type: synthetic\n    prompts: {isl: 8, osl: 4}\n  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      requests: 1\nsweep:\n  type: scenarios\n  runs:\n    - name: small\n      benchmark:\n        dataset:\n          type: synthetic\n          prompts: {isl: 4, osl: 4}\n",
    );
    assert_eq!(
        expanded["variations"][0]["values"]["benchmark"]["datasets"][0]["name"],
        "main"
    );
}

/// A scenario name is the artifact directory name when the run's overrides are
/// nested, and the oracle sanitizes that segment (stripping `:`, `<>:"|?*`,
/// separators and `..`). A name that sanitizes to nothing falls back to the
/// index.
#[test]
fn scenario_name_directory_segment_is_sanitized() {
    let expanded = expand_variations(
        "scenario-unsafe-name.yaml",
        &sweep_doc(
            "sweep:\n  type: scenarios\n  runs:\n    - name: \"qps:100\"\n      benchmark:\n        phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        ),
    );
    let variation = &expanded["variations"][0];
    assert_eq!(variation["label"], "qps:100");
    assert_eq!(variation["dir_name"], "qps100");
}

/// Two authored names that sanitize to the same directory segment must still
/// get distinct directories: the label is unique but the segment is not, and
/// the nested-override branch has no scalar to type-tag. The collision pass
/// qualifies both segments with the coordinate index.
#[test]
fn scenario_names_that_sanitize_alike_get_distinct_directories() {
    let expanded = expand_variations(
        "scenario-dir-clash.yaml",
        &sweep_doc(
            "sweep:\n  type: scenarios\n  runs:\n    - name: \"qps:100\"\n      benchmark:\n        phases: {type: concurrency, concurrency: 1, requests: 1}\n    - name: qps100\n      benchmark:\n        phases: {type: concurrency, concurrency: 2, requests: 1}\n",
        ),
    );
    let dir_names = expanded["variations"]
        .as_array()
        .expect("variations array")
        .iter()
        .map(|variation| variation["dir_name"].as_str().expect("dir_name").to_owned())
        .collect::<Vec<_>>();
    assert_eq!(dir_names, vec!["qps100_0", "qps100_1"]);
}

/// A positional label must not alias an authored one. The authored-name
/// uniqueness gate runs before the positional defaults exist, so an unnamed
/// run at index 0 and a run named `scenario_0` both resolve to `scenario_0`;
/// they would share per-trial seeds and, with nested overrides, one artifact
/// directory.
#[test]
fn scenario_generated_label_cannot_collide_with_an_authored_name() {
    let output = expand_output(
        "scenario-label-clash.yaml",
        &sweep_doc(
            "sweep:\n  type: scenarios\n  runs:\n    - benchmark:\n        phases: {type: concurrency, concurrency: 1, requests: 1}\n    - name: scenario_0\n      benchmark:\n        phases: {type: concurrency, concurrency: 2, requests: 1}\n",
        ),
    );
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("both resolve to the variation label"),
        "{stderr}"
    );
    assert!(stderr.contains("scenario_0"), "{stderr}");
}

#[test]
fn native_expand_rejects_variable_cycles() {
    let source = "schemaVersion: \"2.0\"\nvariables: {a: \"{{ b }}\", b: \"{{ a }}\"}\nbenchmark: {model: m}\n";
    let (_dir, path) = write_config("cycle.yaml", source);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--format",
        "json",
    ])
    .output()
    .expect("run native config expand");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("Circular reference among variables: a, b"),
        "{output:?}"
    );
}

#[test]
fn native_expand_scrubs_environment_secret_from_template_errors() {
    let secret = "sk-parity-env-secret-7f3a";
    // The native sweep-type guard echoes the authored value; the
    // env-substituted credential inside it must be scrubbed.
    let source = "schemaVersion: \"2.0\"\nsweep: {type: \"{{ '${AIPERF_PARITY_TEST_API_KEY}' }}\", parameters: {}}\nbenchmark:\n  model: m\n  endpoint: {url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("secret.yaml", source);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--format",
        "json",
    ])
    .env("AIPERF_PARITY_TEST_API_KEY", secret)
    .output()
    .expect("run native config expand");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        !stderr.contains(secret) && !stdout.contains(secret),
        "{output:?}"
    );
    assert!(stderr.contains("<redacted>"), "{stderr}");
}

/// `config validate`'s static errors are printed inside the load's secret
/// scope, so an env-substituted credential that reaches a diagnostic is
/// scrubbed. The echoing vehicle is a typed field that must be an integer; an
/// invalid endpoint URL cannot serve — the Config-v2 URL diagnostics never
/// echo the authored value by design.
///
/// The vehicle is deliberately a *value*, not a mapping key. The pinned oracle
/// substitutes values only — `{k: substitute_env_vars(v, ...)}` passes `k`
/// through unchanged (`ai-dynamo/aiperf @ 62510dc2b`) — so a reference in a key is
/// never resolved and cannot carry a credential into a diagnostic.
#[test]
fn config_validate_static_errors_scrub_environment_credentials() {
    let secret = "db-password-secret-9f2";
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: \"${DB_PASSWORD}\", osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("static-secret.yaml", source);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .env("DB_PASSWORD", secret)
    .output()
    .expect("run aiperf config validate");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        !stderr.contains(secret) && !stdout.contains(secret),
        "{output:?}"
    );
    assert!(stderr.contains("<redacted>"), "{stderr}");
}

#[test]
fn config_expand_materialization_errors_keep_filename_and_scrub_credentials() {
    let secret = "materialization-secret-canary";
    for sweep in [
        "",
        "sweep:\n  type: grid\n  parameters: {concurrency: [1, 2]}\n",
    ] {
        let source = format!(
            "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{prompts: {{isl: '${{DB_PASSWORD}}', osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n{sweep}"
        );
        let (dir, path) = write_config("materialization-secret.yaml", &source);
        for flag in ["--full", "--show-env"] {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args(["config", "expand"])
            .arg(&path)
            .args([flag, "--format", "json"])
            .env("DB_PASSWORD", secret)
            .output()
            .expect("run config expand materialization refusal");
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(stderr.contains(&path.display().to_string()), "{stderr}");
            assert!(stderr.contains("<redacted>"), "{stderr}");
            assert!(!stderr.contains(secret), "{stderr}");
        }
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
}

/// Accuracy registry admission happens after materialization's inner secret
/// scope returns, so expansion must retain the record until it prints errors.
#[test]
fn config_expand_static_errors_scrub_environment_credentials() {
    let secret = "db-password-expand-static-9f2";
    let base = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  accuracy: {benchmark: \"${DB_PASSWORD}\"}\n";
    let adaptive = "sweep:\n  type: adaptive_search\n  planner: bayesian\n  search_space:\n    - {path: concurrency, lo: 1, hi: 16, kind: int}\n  objectives:\n    - {metric: output_token_throughput, stat: avg, direction: maximize}\n  max_iterations: 20\n";
    for sweep in ["", adaptive] {
        let (_dir, path) = write_config("expand-static-secret.yaml", &format!("{base}{sweep}"));
        for flag in ["--full", "--show-env"] {
            let output = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "config",
                "expand",
                &path.to_string_lossy(),
                flag,
                "--format",
                "json",
            ])
            .env("DB_PASSWORD", secret)
            .output()
            .expect("run aiperf config expand");
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(
                stderr.contains("accuracy.benchmark: unknown accuracy benchmark"),
                "{stderr}"
            );
            assert!(stderr.contains("<redacted>"), "{stderr}");
            assert!(!stderr.contains(secret), "{output:?}");
        }
    }
}

#[test]
fn config_expand_static_refusal_names_the_sweep_coordinate() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nsweep:\n  type: scenarios\n  runs:\n    - name: good\n      benchmark: {}\n    - name: broken\n      benchmark:\n        accuracy: {benchmark: not-a-real-benchmark}\n";
    let (_dir, path) = write_config("expand-bad-coordinate.yaml", source);
    // Selecting the valid coordinate for printing must not skip admission of
    // the rest of the matrix, including before --show-env rendering.
    for flag in ["--full", "--show-env"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "config",
            "expand",
            &path.to_string_lossy(),
            flag,
            "--index",
            "0",
            "--format",
            "json",
        ])
        .output()
        .expect("run aiperf config expand");
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains(&format!(
                "validate variation 1 (broken) in {}",
                path.display()
            )),
            "{stderr}"
        );
        assert!(
            stderr.contains("accuracy.benchmark: unknown accuracy benchmark"),
            "{stderr}"
        );
    }
}

#[test]
fn config_expand_static_refusal_preserves_shared_admission_context() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  accuracy: {benchmark: not-a-real-benchmark}\n";
    let (_dir, path) = write_config("expand-accuracy-message.yaml", source);
    for flag in ["--full", "--show-env"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "config",
            "expand",
            &path.to_string_lossy(),
            flag,
            "--format",
            "json",
        ])
        .env("NO_COLOR", "1")
        .output()
        .expect("run native config expand");
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.starts_with(&format!(
                "aiperf: config invalid: validate variation 0 (base) in {}\n",
                path.display()
            )),
            "{stderr}"
        );
        assert!(
            stderr.contains("caused by: static validation of the resolved run"),
            "{stderr}"
        );
        assert!(
            stderr.contains(
                "accuracy.benchmark: unknown accuracy benchmark \"not-a-real-benchmark\";"
            ),
            "{stderr}"
        );
    }
    // The same shape with a registered id remains a successful JSON preview.
    std::fs::write(&path, source.replace("not-a-real-benchmark", "gsm8k")).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--format",
        "json",
    ])
    .output()
    .expect("run registered accuracy preview");
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    serde_json::from_slice::<serde_json::Value>(&output.stdout).expect("JSON preview");
}

#[test]
fn config_expand_preserves_the_direct_wire_refusal_chain() {
    for spelling in ["workers_max", "workersMax"] {
        let source = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n  runtime: {{workers: 4, {spelling}: 8}}\n"
        );
        let (_dir, path) = write_config("expand-wire-message.yaml", &source);
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", "expand", &path.to_string_lossy(), "--full"])
        .env("NO_COLOR", "1")
        .output()
        .expect("run direct-wire refusal preview");
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.starts_with(&format!(
                "aiperf: config invalid: validate variation 0 (base) in {}\n",
                path.display()
            )),
            "{stderr}"
        );
        assert!(
            stderr
                .contains("caused by: validate the resolved run against the direct wire contract"),
            "{stderr}"
        );
        assert!(
            stderr.contains(
                "caused by: direct benchmark run field `cfg.runtime.workers_max` is not supported"
            ),
            "{stderr}"
        );
    }
}

/// This value passes materialization and fails only engine static admission,
/// after the point where the materializer's nested secret scope closes.
#[test]
fn config_expand_static_errors_scrub_environment_credentials_before_any_preview() {
    let secret = "db-password-static-admission-canary-9f2";
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  accuracy: {benchmark: \"${DB_PASSWORD}\"}\n";
    let (_dir, path) = write_config("static-admission-secret.yaml", source);
    for format in ["text", "json", "yaml"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "config",
            "expand",
            path.to_str().unwrap(),
            "--format",
            format,
            "--show-env",
        ])
        .env("DB_PASSWORD", secret)
        .output()
        .expect("run config expand");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "no preview: {output:?}");
        assert!(!stderr.contains(secret), "{output:?}");
        assert!(stderr.contains("<redacted>"), "{stderr}");
        assert!(
            stderr.contains("static validation of the resolved run"),
            "{stderr}"
        );
        assert!(
            !stderr.contains("# Config-v2 environment overlay fields"),
            "{stderr}"
        );
    }
}

#[test]
fn non_mapping_variables_block_is_refused() {
    let source = "schemaVersion: \"2.0\"\nvariables: [1, 2]\nbenchmark:\n  model: \"m-{{ 1 }}\"\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("variables-list.yaml", source);
    let output = validate(&path);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(stderr.contains("expected a map"), "{stderr}");
}

/// The SageMaker derivation runs on the `config validate` seam
/// too — a set endpointName exempts `urls`, derives the runtime host, and
/// still requires the region.
#[test]
fn config_validate_applies_the_sagemaker_derivation() {
    let clean = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, awsRegion: us-west-2, sagemaker: {endpointName: my-endpoint}}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("sagemaker.yaml", clean);
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "{stdout}"
    );

    let no_region = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, sagemaker: {endpointName: my-endpoint}}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir2, path2) = write_config("sagemaker-no-region.yaml", no_region);
    let output = validate(&path2);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        stderr.contains("SageMaker endpoints require --aws-region"),
        "{stderr}"
    );

    let readiness = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, awsRegion: us-west-2, waitForModelTimeout: 5, sagemaker: {endpointName: my-endpoint}}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir3, path3) = write_config("sagemaker-readiness.yaml", readiness);
    let output = validate(&path3);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        stderr.contains("is not supported with the SageMaker transport"),
        "{stderr}"
    );
}

#[test]
fn native_expand_rejects_template_amplifier_quickly() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: \"{{ 'x' * 10**9 }}\"\n";
    let (_dir, path) = write_config("amplifier.yaml", source);
    let started = std::time::Instant::now();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--format",
        "json",
    ])
    .output()
    .expect("run native config expand");
    assert!(started.elapsed() < std::time::Duration::from_secs(10));
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("engine ran out of fuel")
            || stderr.contains("repeated string is too large"),
        "{output:?}"
    );
}

#[test]
fn native_config_rejects_utf16_before_yaml_parsing() {
    let (_dir, path) = write_config("utf16.yaml", "");
    let mut bytes = vec![0xff, 0xfe];
    bytes.extend(
        "schemaVersion: \"2.0\"\nbenchmark: {}\n"
            .encode_utf16()
            .flat_map(u16::to_le_bytes),
    );
    std::fs::write(&path, bytes).expect("write UTF-16 config");
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid utf-8 sequence"), "{stderr}");
}

#[test]
fn file_block_size_zero_is_rejected_before_loading() {
    for (name, dataset, expected) in [
        (
            "file-block-zero.yaml",
            "{type: file, path: /dev/null, format: mooncake_trace, blockSize: 0}",
            "dataset.options.block_size",
        ),
        (
            "synthetic-block-zero.yaml",
            "{type: synthetic, prompts: {isl: 8, osl: 4, blockSize: 0}}",
            "dataset.prompts.block_size",
        ),
        (
            "file-entries-zero.yaml",
            "{type: file, path: /dev/null, format: mooncake_trace, entries: 0}",
            "dataset.entries",
        ),
        (
            "public-entries-zero.yaml",
            "{type: public, dataset: sharegpt, entries: 0}",
            "dataset.entries",
        ),
    ] {
        let (_dir, path) = write_config(
            name,
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {dataset}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected), "{name}: {stderr}");
    }
}

/// The shared typed validator refuses the oracle's
/// file/public source and synthesis rules for Config-v2 authoring
/// (pinned ai-dynamo/aiperf @ 62510dc2b).
#[test]
fn file_dataset_source_xor_is_rejected_before_loading() {
    for (name, dataset) in [
        (
            "file-both-sources.yaml",
            "{type: file, path: /dev/null, format: mooncake_trace, records: [{text: hello}]}",
        ),
        (
            "file-no-source.yaml",
            "{type: file, format: mooncake_trace}",
        ),
    ] {
        let (_dir, path) = write_config(
            name,
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {dataset}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("dataset requires exactly one source"),
            "{name}: {stderr}"
        );
    }
}

#[test]
fn file_records_multi_pool_requires_random_pool_format() {
    let (_dir, path) = write_config(
        "file-multi-pool-mooncake.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: file, format: mooncake_trace, records: {pool_a: [{text: hello}]}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("dict-of-lists (multi-pool) is only valid for format: random_pool"),
        "{stderr}"
    );
}

#[test]
fn trace_synthesis_bounds_are_validated() {
    for (name, synthesis, expected) in [
        (
            "synthesis-speedup-zero.yaml",
            "{speedupRatio: 0}",
            "dataset.synthesis.speedup_ratio",
        ),
        (
            "synthesis-max-osl-zero.yaml",
            "{maxOsl: 0}",
            "dataset.synthesis.max_osl",
        ),
        (
            "synthesis-idle-gap-negative.yaml",
            "{idleGapCapSeconds: -1}",
            "dataset.synthesis.idle_gap_cap_seconds",
        ),
    ] {
        let (_dir, path) = write_config(
            name,
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {{type: file, path: /dev/null, format: mooncake_trace, synthesis: {synthesis}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected), "{name}: {stderr}");
    }
}

/// The multi-pool restriction must not reject the
/// native object-document formats: `otel_genai` and `aiperf_trace` take
/// `records` as one JSON object document, and the oracle's rule has no
/// counterpart for them (native-only formats).
#[test]
fn file_object_document_records_validate_for_native_document_formats() {
    for (name, dataset) in [
        (
            "file-otel-document.yaml",
            "{type: file, format: otel_genai, records: {resourceSpans: []}}",
        ),
        (
            "file-aiperf-trace-document.yaml",
            "{type: file, format: aiperf_trace, records: {schema: \"aiperf.trace.v1\", session_id: 1, block_size: 16, segments: [], inference_calls: []}}",
        ),
    ] {
        let (_dir, path) = write_config(
            name,
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {dataset}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(0), "{name}: {out:?}");
    }
}

/// The oracle's envelope accepts a lone snake_case `multi_run` section (its
/// canonical spelling: pinned ai-dynamo/aiperf @ 62510dc2b; the kube surface
/// calls it the snake_case spelling). Native accepts it through the
/// declaration-driven `multi_run` alias; this pins lone-snake acceptance on the
/// document path, under both inner-key spellings, with identical section
/// semantics.
#[test]
fn lone_multi_run_snake_key_is_accepted_with_identical_semantics() {
    for (name, section) in [
        ("lone-snake-camel-inner.yaml", "multi_run: {numRuns: 2}"),
        ("lone-snake-snake-inner.yaml", "multi_run: {num_runs: 2}"),
    ] {
        let (_dir, path) = write_config(
            name,
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n{section}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(0), "{name}: {out:?}");
    }

    // The section's domain rules fire identically under the snake spelling.
    let (_dir, path) = write_config(
        "lone-snake-invalid.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\nmulti_run: {num_runs: 0}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("multiRun numRuns must be between 1 and 10"),
        "{stderr}"
    );
}

#[test]
fn profile_rejects_zero_block_size_before_opening_file() {
    for flag in [
        "--isl-block-size",
        "--prompt-input-tokens-block-size",
        "--synthetic-input-tokens-block-size",
    ] {
        let out = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            flag,
            "0",
            "--input-file",
            "/nonexistent/trace.jsonl",
        ])
        .output()
        .expect("run aiperf profile");
        assert!(!out.status.success(), "{flag}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("--isl-block-size"), "{flag}: {stderr}");
        assert!(stderr.contains("not in 1..="), "{flag}: {stderr}");
        assert!(!stderr.contains("nonexistent"), "{flag}: {stderr}");
    }
}

#[test]
fn unknown_benchmark_fields_are_rejected_without_being_dropped() {
    let (_dir, path) = write_config(
        "unknown_benchmark_field.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n\x20 model: m\n\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\x20 misspelledRuntime: true\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("misspelledRuntime"), "stderr: {stderr}");
}

#[test]
fn accuracy_yaml_rejects_invalid_and_unknown_fields() {
    for (name, accuracy, expected) in [
        (
            "unknown",
            "{benchmark: gsm8k, misspelledShots: 2}",
            "misspelledShots",
        ),
        ("negative_shots", "{benchmark: gsm8k, nShots: -1}", "nShots"),
        ("missing_benchmark", "{nShots: 2}", "benchmark"),
    ] {
        let (_dir, path) = write_config(
            &format!("{name}.yaml"),
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n  accuracy: {accuracy}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name} should fail");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected), "{name}: {stderr}");
    }
}

/// `config validate` must refuse an accuracy benchmark or grader id the
/// native registry does not register.
///
/// The published Config-v2 schema closes `$defs/AccuracyBenchmarkType` and
/// `$defs/AccuracyGraderType`, and the oracle types both fields as its
/// `ExtensibleStrEnum` plugin enums, so an unregistered id is a config-load
/// error there. `config validate` therefore refuses a config the published
/// contract forbids and no evaluator can load.
///
/// Oracle transcript (pinned checkout `62510dc2b`, `.venv/bin/python -m aiperf
/// config validate`):
///   accuracy: {benchmark: not-a-real-benchmark}
///     -> exit 1, "Input should be 'mmlu', 'mmlu_pro', ... [type=enum, ...]"
///   accuracy: {benchmark: gsm8k, grader: not-a-grader}
///     -> exit 1, "Input should be 'exact_match', 'math', ... [type=enum, ...]"
#[test]
fn accuracy_selection_rejects_unregistered_benchmark_and_grader() {
    for (name, accuracy, expected) in [
        (
            "unknown_benchmark",
            "{benchmark: not-a-real-benchmark}",
            "not-a-real-benchmark",
        ),
        (
            "unknown_grader",
            "{benchmark: gsm8k, grader: not-a-grader}",
            "not-a-grader",
        ),
    ] {
        let (_dir, path) = write_config(
            &format!("{name}.yaml"),
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n  accuracy: {accuracy}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name} must fail: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains("config invalid"), "{name}: {stderr}");
        assert!(stderr.contains(expected), "{name}: {stderr}");
        assert!(
            stderr.contains("available benchmarks:") || stderr.contains("available graders:"),
            "the refusal names the registered inventory: {name}: {stderr}"
        );
    }
}

/// A preview must never accept a run that execution refuses.
///
/// `profile` runs full static admission (`validate_run_in_parent` =
/// `validate_run_static` + the direct-wire check) on every variation before it
/// spawns its `--execute-v2` child, and the oracle's `config expand` loads the
/// document through the same pipeline as `profile`
/// (ai-dynamo/aiperf @ 62510dc2b `src/aiperf/config/loader/plan.py:151` ->
/// `load_config`), where an unknown `accuracy.benchmark` id is a pydantic enum
/// error at config load. Native `config expand` applied only the direct-wire
/// framing check, so it previewed a variation that `config validate` and
/// `profile` both refused.
#[test]
fn expand_refuses_the_accuracy_selection_validate_refuses() {
    let (_dir, path) = write_config(
        "expand_unknown_accuracy.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  accuracy: {benchmark: not-a-real-benchmark}\n",
    );
    let validated = validate(&path);
    assert_eq!(
        validated.status.code(),
        Some(1),
        "config validate must refuse the document: {validated:?}"
    );
    let validated_stderr = String::from_utf8_lossy(&validated.stderr);
    assert!(
        validated_stderr.contains("not-a-real-benchmark"),
        "{validated_stderr}"
    );
    assert!(
        validated_stderr.contains("available benchmarks:"),
        "{validated_stderr}"
    );
    let expanded = expand(&path);
    assert_eq!(
        expanded.status.code(),
        Some(1),
        "config expand must refuse a document config validate and profile refuse: {expanded:?}"
    );
    assert!(expanded.stdout.is_empty(), "{expanded:?}");
    let stderr = String::from_utf8_lossy(&expanded.stderr);
    assert!(stderr.contains("not-a-real-benchmark"), "{stderr}");
    assert!(stderr.contains("available benchmarks:"), "{stderr}");
    let with_env = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "expand", &path.to_string_lossy(), "--show-env"])
    .output()
    .expect("expand refused config with show-env");
    assert_eq!(with_env.status.code(), Some(1), "{with_env:?}");
    assert!(with_env.stdout.is_empty(), "{with_env:?}");
    assert!(
        String::from_utf8_lossy(&with_env.stderr).contains("not-a-real-benchmark"),
        "{with_env:?}"
    );
}

/// Expand statically admits materialized coordinates rather than the authored
/// base. A base-only accuracy defect that every coordinate repairs is therefore
/// still refused by validate but does not block expansion.
#[test]
fn expand_allows_invalid_base_accuracy_when_sweep_repairs_it() {
    let (_dir, path) = write_config(
        "repaired-base-accuracy.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  accuracy: {benchmark: not-a-real-benchmark}\nsweep:\n  type: grid\n  parameters:\n    accuracy.benchmark: [mmlu, gpqa_diamond]\n",
    );
    let validated = validate(&path);
    let expanded = expand(&path);
    assert_eq!(validated.status.code(), Some(1), "{validated:?}");
    assert_eq!(expanded.status.code(), Some(0), "{expanded:?}");
    let preview: serde_json::Value =
        serde_json::from_slice(&expanded.stdout).expect("repaired-base expansion JSON");
    assert_eq!(preview["variations"].as_array().map(Vec::len), Some(2));
}

/// A sweep coordinate's application-static admission is what resolves the
/// accuracy registry; preparation and the direct-wire check do not. A valid
/// base plus a coordinate carrying `not-a-real-benchmark` therefore
/// discriminates the per-coordinate `validate_run_static` call, unlike the
/// gamma fixture whose bad value fails earlier during canonical preparation.
#[test]
fn coordinate_application_static_admission_refuses_an_unregistered_accuracy_benchmark() {
    let body = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  accuracy: {benchmark: mmlu}\nsweep:\n  type: grid\n  parameters:\n    accuracy.benchmark: [mmlu, not-a-real-benchmark]\n";

    // Valid-coordinate control: the same shape with two registered ids
    // validates and expands to both coordinates.
    let control = body.replace("[mmlu, not-a-real-benchmark]", "[mmlu, gsm8k]");
    let (_control_dir, control_path) = write_config("coordinate-accuracy-control.yaml", &control);
    let validated_control = validate(&control_path);
    assert_eq!(
        validated_control.status.code(),
        Some(0),
        "a valid base and registered coordinates must validate: {validated_control:?}"
    );
    let expanded_control = expand(&control_path);
    assert_eq!(
        expanded_control.status.code(),
        Some(0),
        "a valid base and registered coordinates must expand: {expanded_control:?}"
    );
    let variations: serde_json::Value =
        serde_json::from_slice(&expanded_control.stdout).expect("decode control expansion");
    assert_eq!(
        variations["variations"].as_array().map(Vec::len),
        Some(2),
        "the control previews both coordinates: {variations}"
    );

    // The unregistered coordinate is refused by both boundaries, and neither
    // emits a preview.
    let (_dir, path) = write_config("coordinate-accuracy-invalid.yaml", body);
    let validated = validate(&path);
    assert_eq!(validated.status.code(), Some(1), "{validated:?}");
    assert!(validated.stdout.is_empty(), "{validated:?}");
    let stderr = String::from_utf8_lossy(&validated.stderr);
    assert!(
        stderr.contains("validate sweep coordinate 1"),
        "the refusal names the offending coordinate: {stderr}"
    );
    assert!(
        stderr.contains("unknown accuracy benchmark"),
        "application-static admission resolves the registry: {stderr}"
    );
    assert!(stderr.contains("not-a-real-benchmark"), "{stderr}");
    assert!(stderr.contains("available benchmarks:"), "{stderr}");

    let expanded = expand(&path);
    assert_eq!(expanded.status.code(), Some(1), "{expanded:?}");
    assert!(
        expanded.stdout.is_empty(),
        "a refusal emits no preview: {expanded:?}"
    );
    let expanded_stderr = String::from_utf8_lossy(&expanded.stderr);
    assert!(
        expanded_stderr.contains("unknown accuracy benchmark"),
        "{expanded:?}"
    );
    assert!(
        expanded_stderr.contains("not-a-real-benchmark"),
        "{expanded:?}"
    );
}

/// Process-wide admission overrides gate expansion even when a valid document
/// does not use the corresponding transport, timing or progress feature.
#[test]
fn expand_and_validate_share_process_environment_refusals() {
    let variables = [
        (
            "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID",
            "true",
            "maybe",
        ),
        ("AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL", "900", "-1"),
        ("AIPERF_TIMING_RATE_RAMP_UPDATE_INTERVAL", "0.1", "0"),
        ("AIPERF_UI_MIN_UPDATE_PERCENT", "1", "0"),
    ];
    let (_dir, path) = write_config(
        "environment-admission.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let run = |subcommand: &str, override_value: Option<(&str, &str)>| {
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["config", subcommand])
            .arg(&path)
            .arg("--show-env");
        for (variable, valid, _) in variables {
            command.env(variable, valid);
        }
        if let Some((variable, invalid)) = override_value {
            command.env(variable, invalid);
        }
        command.output().expect("run config environment admission")
    };
    for subcommand in ["validate", "expand"] {
        let output = run(subcommand, None);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
    }
    for (variable, _, invalid) in variables {
        let validated = run("validate", Some((variable, invalid)));
        let expanded = run("expand", Some((variable, invalid)));
        assert_eq!(
            validated.status.code(),
            Some(1),
            "{variable}: {validated:?}"
        );
        assert_eq!(expanded.status.code(), Some(1), "{variable}: {expanded:?}");
        assert!(expanded.stdout.is_empty(), "{variable}: {expanded:?}");
        assert_eq!(
            expanded.stderr, validated.stderr,
            "{variable}: {expanded:?}"
        );
        assert!(
            String::from_utf8_lossy(&expanded.stderr).contains(variable),
            "{variable}: {expanded:?}"
        );
    }
}

/// The admitted spellings stay what the oracle admits: canonical names and
/// their aliases, case-insensitively. A registered selection still validates.
#[test]
fn accuracy_selection_admits_registered_alias_spellings() {
    for (name, benchmark) in [
        ("canonical", "mmlu-pro"),
        ("underscore_alias", "mmlu_pro"),
        ("upper_case", "MMLU"),
        ("bigbench_dashed_alias", "bigbench-hard"),
        ("aime24_dashed_alias", "aime-2024"),
        ("aime25_dashed_alias", "aime-2025"),
        ("grader_alias", "gsm8k"),
    ] {
        let grader = if name == "grader_alias" {
            ", grader: exact_match"
        } else {
            ""
        };
        let (_dir, path) = write_config(
            &format!("{name}.yaml"),
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n  accuracy: {{benchmark: {benchmark}{grader}}}\n"
            ),
        );
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(0), "{name} must pass: {out:?}");
        let expanded = expand(&path);
        assert_eq!(expanded.status.code(), Some(0), "{name}: {expanded:?}");
        let preview: serde_json::Value =
            serde_json::from_slice(&expanded.stdout).expect("registered accuracy preview JSON");
        assert_eq!(preview["variations"].as_array().unwrap().len(), 1);
    }
}

/// The published accuracy enums and the runtime's *declared* spellings
/// are the same set, in both directions.
///
/// `config validate` now resolves the authored ids against
/// `AccuracyRegistry`, so the schema's closed enum may neither forbid an id
/// the runtime admits (a valid config rejected by editors and schema-checking
/// CI) nor list an id the runtime refuses (an editor suggesting a config that
/// fails validation). Pinning equality here means a new benchmark, a new
/// alias, or a schema re-bless that moves only one side fails closed.
///
/// Scope: the registry's declared canonical names and aliases. Admission is
/// wider than the declared keys — it also folds Unicode case and `-`/`_` —
/// so this pins the raw inventory, not every accepted spelling. Surrounding
/// whitespace is preserved and therefore rejected, not folded.
#[test]
fn accuracy_schema_enum_equals_the_registry_declared_spellings() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let registry = AccuracyRegistry::builtin();
    for (kind, spellings) in [
        (
            "AccuracyBenchmarkType",
            registry.benchmark_spellings().collect::<Vec<_>>(),
        ),
        (
            "AccuracyGraderType",
            registry.grader_spellings().collect::<Vec<_>>(),
        ),
    ] {
        let mut published = schema["$defs"][kind]["enum"]
            .as_array()
            .expect("accuracy IDs must be a schema enum")
            .iter()
            .map(|value| value.as_str().expect("accuracy enum entries are strings"))
            .collect::<Vec<_>>();
        let mut admitted = spellings;
        published.sort_unstable();
        admitted.sort_unstable();
        assert_eq!(
            published, admitted,
            "Config-v2 schema {kind} and the native registry disagree"
        );
    }
}

#[test]
fn endpoint_schema_accepts_every_native_registry_id() {
    // The native resolver accepts every frozen builtin registry id as
    // `endpoint.type`, so the contract schema's EndpointType enum must not
    // reject any of them.
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let allowed = schema["$defs"]["EndpointType"]["enum"]
        .as_array()
        .expect("EndpointType must be a schema enum");
    let registry = aiperf_core::endpoints::EndpointRegistryBuilder::with_builtins()
        .expect("builtin endpoint registry")
        .freeze();
    for id in registry.canonical_ids() {
        assert!(
            allowed
                .iter()
                .any(|value| value.as_str() == Some(id.as_str())),
            "Config-v2 schema EndpointType rejects native ID {}",
            id.as_str()
        );
    }
}

/// The native decoder accepts `synthesis.cacheBustTarget` on
/// trace-synthesis datasets (the `cacheBustTarget` serde alias on
/// `ConfigSynthesis::cache_bust_target`), so the contract schema's closed
/// `SynthesisConfig` must admit the field — with exactly the seven snake_case
/// `CacheBustTarget` spellings the runtime consumes, and no others.
///
/// The property pin below is the whole native authoring surface, not just the
/// cache-bust field: `ConfigSynthesis` is `#[serde(deny_unknown_fields)]` and
/// declares seventeen logical fields. The schema pins eighteen spellings,
/// including both allowDatasetWrap and allow_dataset_wrap, and no more (the
/// native-only members — `corpus`,
/// `datasetSamplingStrategy`, `idleGapCapSeconds`, `maxContextLength`,
/// `tStarRandomSeed`, and the `trajectoryStart*` ratios — are documented
/// native extensions of the oracle's eight-field `SynthesisConfig`). The
/// decoder also accepts each field's snake_case canonical name alongside its
/// camelCase alias, which the repo's option-surface convention does not treat
/// as schema drift; the load-bearing direction here is "and no more".
#[test]
fn synthesis_schema_admits_native_cache_bust_target() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");
    let synthesis = &schema["$defs"]["SynthesisConfig"];
    assert_eq!(
        synthesis["additionalProperties"], false,
        "SynthesisConfig must stay closed"
    );
    assert_eq!(
        synthesis["properties"]
            .as_object()
            .expect("SynthesisConfig properties")
            .keys()
            .map(String::as_str)
            .collect::<std::collections::BTreeSet<_>>(),
        [
            "speedupRatio",
            "prefixLenMultiplier",
            "prefixRootMultiplier",
            "promptLenMultiplier",
            "outputLenMultiplier",
            "maxIsl",
            "maxOsl",
            "allowDatasetWrap",
            "allow_dataset_wrap",
            "cacheBustTarget",
            "corpus",
            "maxContextLength",
            "idleGapCapSeconds",
            "trajectoryStartMinRatio",
            "trajectoryStartMaxRatio",
            "useThinkTimeOnly",
            "tStarRandomSeed",
            "datasetSamplingStrategy",
        ]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>(),
        "SynthesisConfig property set drifted"
    );
    assert_eq!(
        synthesis["properties"]["useThinkTimeOnly"]["type"], "boolean",
        "think-time-only must be a schema boolean"
    );
    let admitted = synthesis["properties"]["cacheBustTarget"]["enum"]
        .as_array()
        .expect("cacheBustTarget must be a schema string enum")
        .iter()
        .map(|value| value.as_str().expect("enum entries are strings"))
        .collect::<std::collections::BTreeSet<_>>();
    // The native consumed set: the serde snake_case spelling of every
    // `CacheBustTarget` variant (`rename_all = "snake_case"`). Native
    // accepts any string here and the runtime silently ignores unknown
    // spellings; this list is hand-enumerated, so a new `CacheBustTarget`
    // variant must also be added here and to the schema enum to keep this
    // pin honest.
    let native = [
        aiperf_core::config::model::dataset::CacheBustTarget::None,
        aiperf_core::config::model::dataset::CacheBustTarget::SystemPrefix,
        aiperf_core::config::model::dataset::CacheBustTarget::SystemSuffix,
        aiperf_core::config::model::dataset::CacheBustTarget::FirstTurnPrefix,
        aiperf_core::config::model::dataset::CacheBustTarget::FirstTurnSuffix,
        aiperf_core::config::model::dataset::CacheBustTarget::WarmupIsolationSystem,
        aiperf_core::config::model::dataset::CacheBustTarget::WarmupIsolationFirstTurn,
    ]
    .into_iter()
    .map(|target| match serde_json::to_value(target) {
        Ok(serde_json::Value::String(spelling)) => spelling,
        other => panic!("CacheBustTarget must serialize as a string: {other:?}"),
    })
    .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        admitted,
        native.iter().map(String::as_str).collect(),
        "schema cacheBustTarget enum must equal the native accept set"
    );
    assert!(
        !admitted.contains("bogus"),
        "schema must reject spellings outside the native set"
    );
}

/// `benchmark.transport` carries a typed `dry_run` arm mirroring the
/// native `DryRunConfig` decode surface (snake_case, closed, `type` tag
/// required), while every other transport object stays freeform behind a
/// `not`-fence that routes `type: "dry_run"` objects through the typed arm.
#[test]
fn transport_schema_types_the_dry_run_arm() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../contracts/config/v2/aiperf-config.schema.json");
    let schema: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read Config-v2 schema"))
            .expect("parse Config-v2 schema");

    // The typed arm mirrors `DryRunConfig` in
    // the core crate's config transport model; the option-surface parity gate
    // decode-probes every advertised leaf, so this set cannot drift quietly.
    let transport = &schema["$defs"]["DryRunTransport"];
    assert_eq!(transport["additionalProperties"], false);
    assert_eq!(transport["required"], serde_json::json!(["type"]));
    assert_eq!(transport["properties"]["type"]["const"], "dry_run");
    let properties = transport["properties"]
        .as_object()
        .expect("DryRunTransport carries properties");
    let expected: std::collections::BTreeSet<&str> = [
        "type",
        "ttft_ms",
        "itl_ms",
        "ttft_per_isl_token_ms",
        "ttft_concurrency_quad_ms",
        "itl_per_osl_token_ms",
        "itl_concurrency_lin_ms",
        "ttft_jitter_cv",
        "itl_jitter_cv",
        "seed",
        "latency_model",
        "kv_utilization",
        "clock",
        "virtual_workers",
    ]
    .into_iter()
    .collect();
    let actual: std::collections::BTreeSet<&str> = properties.keys().map(String::as_str).collect();
    assert_eq!(actual, expected, "DryRunTransport property set drifted");
    assert_eq!(
        transport["properties"]["latency_model"]["anyOf"][0]["enum"],
        serde_json::json!(["linear", "aiconfigurator_polynomial", "recorded"])
    );
    assert_eq!(
        transport["properties"]["clock"]["anyOf"][0]["enum"],
        serde_json::json!(["sim", "real"])
    );
    let workers = &schema["$defs"]["DryRunVirtualWorkersConfig"];
    assert_eq!(workers["additionalProperties"], false);
    assert_eq!(
        workers["properties"]["contention_scope"]["anyOf"][0]["enum"],
        serde_json::json!(["global", "worker_local"])
    );
    let profile = &schema["$defs"]["DryRunVirtualWorkerProfile"];
    assert_eq!(profile["additionalProperties"], false);
    assert_eq!(profile["required"], serde_json::json!(["worker"]));

    // Factory-owned fields survive for the other supported discriminants, but
    // the typed dry-run arm cannot be bypassed by an unrestricted object.
    let arms = schema["$defs"]["BenchmarkConfig"]["properties"]["transport"]["anyOf"]
        .as_array()
        .expect("transport is an anyOf combiner");
    assert_eq!(arms.len(), 3, "typed arm, fenced freeform arm, null arm");
    assert_eq!(arms[0]["$ref"], "#/$defs/DryRunTransport");
    assert_eq!(arms[1]["type"], "object");
    assert_eq!(arms[1]["additionalProperties"], true);
    assert_eq!(arms[1]["required"], serde_json::json!(["type"]));
    assert_eq!(
        arms[1]["properties"]["type"]["enum"],
        serde_json::json!(["http", "sagemaker", "grpc", "websocket", "plugin"])
    );
    assert_eq!(arms[2]["type"], "null");
}

/// The schema-advertised typed dry_run shape materializes through the native
/// validator end to end.
#[test]
fn typed_dry_run_transport_config_validates_natively() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  transport:\n    type: dry_run\n    ttft_ms: 10\n    itl_ms: 2\n    ttft_per_isl_token_ms: 0.01\n    ttft_concurrency_quad_ms: 0.0\n    itl_per_osl_token_ms: 0.02\n    itl_concurrency_lin_ms: 0.0\n    ttft_jitter_cv: 0.1\n    itl_jitter_cv: 0.1\n    seed: 7\n    latency_model: linear\n    kv_utilization: 0.5\n    clock: sim\n    virtual_workers:\n      enabled: true\n      width: 4\n      contention_scope: worker_local\n      profiles:\n        - {worker: 0, ttft_multiplier: 1.5, itl_multiplier: 0.5}\n";
    let (_dir, path) = write_config("typed-dry-run.yaml", source);
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "{stdout}"
    );
}

/// The closed typed arm has a native twin: unknown keys under a `dry_run`
/// transport are rejected before execution (mirrors the schema fence).
#[test]
fn typed_dry_run_transport_rejects_unknown_keys_natively() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n  transport: {type: dry_run, ttft_ms: 10, bogus_field: true}\n";
    let (_dir, path) = write_config("typed-dry-run-bogus.yaml", source);
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("bogus_field"),
        "unknown dry_run key must be named: {stderr}"
    );
}

#[test]
fn template_nonstring_payload_template_is_rejected_by_config_validate() {
    for (value, kind) in [
        ("42", "number"),
        ("false", "boolean"),
        ("null", "null"),
        ("[]", "array"),
        ("{secret: never-echo}", "object"),
    ] {
        for endpoint in ["template", "raw"] {
            let source = format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    type: {endpoint}\n    url: http://127.0.0.1:8000\n    template: {{body: '{{\"prompt\":\"fixture\"}}'}}\n    extra: {{payload_template: {value}}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            );
            let (_dir, path) = write_config("nonstring-template.yaml", &source);
            let out = validate(&path);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if endpoint == "template" {
                assert_eq!(out.status.code(), Some(1), "{out:?}");
                assert!(
                    stderr.contains("payload_template must be a string"),
                    "{stderr}"
                );
                assert!(stderr.contains(&format!("got {kind};")), "{stderr}");
                assert!(!stderr.contains("never-echo"), "{stderr}");
            } else {
                assert_eq!(out.status.code(), Some(0), "{out:?}");
            }
        }
    }
}

#[test]
fn template_nonstring_response_field_is_rejected_by_config_validate() {
    for value in ["42", "false", "null", "[]", "{secret: never-echo}"] {
        for endpoint in ["template", "raw"] {
            let source = format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    type: {endpoint}\n    url: http://127.0.0.1:8000\n    template: {{body: '{{\"prompt\":\"fixture\"}}'}}\n    extra: {{response_field: {value}}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            );
            let (_dir, path) = write_config("nonstring-selector.yaml", &source);
            let out = validate(&path);
            let stderr = String::from_utf8_lossy(&out.stderr);
            if endpoint == "template" {
                assert_eq!(out.status.code(), Some(1), "{out:?}");
                assert!(
                    stderr.contains("response_field must be a string"),
                    "{stderr}"
                );
                assert!(!stderr.contains("never-echo"), "{stderr}");
            } else {
                assert_eq!(out.status.code(), Some(0), "{out:?}");
            }
        }
    }
}

fn expand(path: &Path) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "config",
        "expand",
        &path.to_string_lossy(),
        "--full",
        "--format",
        "json",
    ])
    .output()
    .expect("run aiperf config expand")
}

/// Exact-token wide-integer capture for the expand controls: serde_yaml
/// visits `u128`/`i128` for wide lexemes, so a quoted string or a
/// float-rounded payload fails the visit instead of passing a substring
/// check. (A 64-bit-domain `serde_json::Value` parse of the JSON output
/// would round the wide ids; a `Value` parse of the YAML output rejects the
/// out-of-range number outright — neither can prove exactness, so the arms
/// below assert on raw text / exact-token visits instead.)
#[derive(Debug, PartialEq)]
struct ExactWideId(String);

impl<'de> serde::Deserialize<'de> for ExactWideId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Item;
        impl serde::de::Visitor<'_> for Item {
            type Value = ExactWideId;
            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str("a bare integer lexeme")
            }
            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E> {
                Ok(ExactWideId(value.to_string()))
            }
            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E> {
                Ok(ExactWideId(value.to_string()))
            }
            fn visit_u128<E>(self, value: u128) -> Result<Self::Value, E> {
                Ok(ExactWideId(value.to_string()))
            }
            fn visit_i128<E>(self, value: i128) -> Result<Self::Value, E> {
                Ok(ExactWideId(value.to_string()))
            }
            fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Err(E::custom("a float payload means the wide id rounded"))
            }
            fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Err(E::custom("a string payload means the wide id was quoted"))
            }
            fn visit_string<E: serde::de::Error>(self, _: String) -> Result<Self::Value, E> {
                Err(E::custom("a string payload means the wide id was quoted"))
            }
        }
        deserializer.deserialize_any(Item)
    }
}

/// The exact records path of one expanded benchmark variation.
#[derive(serde::Deserialize)]
struct ExpandBenchmarkExact {
    datasets: Vec<ExpandDatasetExact>,
}

#[derive(serde::Deserialize)]
struct ExpandDatasetExact {
    records: Vec<ExpandRecordExact>,
}

#[derive(serde::Deserialize)]
struct ExpandRecordExact {
    hash_ids: Vec<ExactWideId>,
}

#[derive(serde::Deserialize)]
struct ExpandYamlExact {
    variations: Vec<ExpandVariationExact>,
}

#[derive(serde::Deserialize)]
struct ExpandVariationExact {
    benchmark: ExpandBenchmarkExact,
}

/// The same records path with `Box<RawValue>` exact-text capture for the
/// JSON arm (serde_json without arbitrary_precision rounds wide integers,
/// so only the raw text carries the exact lexemes; `RawValue` is exported
/// at `serde_json::value`, not the crate root).
#[derive(serde::Deserialize)]
struct ExpandJsonExact {
    variations: Vec<ExpandJsonVariation>,
}

#[derive(serde::Deserialize)]
struct ExpandJsonVariation {
    benchmark: ExpandJsonBenchmark,
}

#[derive(serde::Deserialize)]
struct ExpandJsonBenchmark {
    datasets: Vec<ExpandJsonDataset>,
}

#[derive(serde::Deserialize)]
struct ExpandJsonDataset {
    records: Vec<ExpandJsonRecord>,
}

#[derive(serde::Deserialize)]
struct ExpandJsonRecord {
    hash_ids: Vec<Box<serde_json::value::RawValue>>,
}

/// `config expand --full`/`--index 0` keep authored wide recorded
/// identifiers as exact bare digits at the records path in every output
/// format. Each format's check is lossless about path, type, and numeric
/// token: JSON compares each id's captured raw text (a quoted or
/// float-rounded payload cannot compare equal), YAML parses through the
/// exact-token visitor above, and Text re-parses each variation's indented
/// YAML body through the same visitor.
#[test]
fn expand_full_keeps_wide_record_ids_exact() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset:\n    type: file\n    format: weka_trace\n    sampling: sequential\n    options: {}\n    records: [{hash_ids: [18446744073709551616, 18446744073709551617]}]\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("wide-records.yaml", source);
    let bare_a = "18446744073709551616";
    let bare_b = "18446744073709551617";
    // --full and --index-0 (which implies full) × JSON/YAML/Text.
    for format in ["json", "yaml", "text"] {
        for full in [true, false] {
            let mut command = std::process::Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )));
            command.args(["config", "expand", &path.to_string_lossy()]);
            if full {
                command.arg("--full");
            } else {
                command.args(["--index", "0"]);
            }
            command.args(["--format", format]);
            let out = command.output().expect("run aiperf config expand");
            assert_eq!(out.status.code(), Some(0), "{format}/{full}: {out:?}");
            let text = String::from_utf8_lossy(&out.stdout);
            // No quoted lexeme in any quoting style, in any format.
            assert!(
                !text.contains(&format!(r#""{bare_a}""#))
                    && !text.contains(&format!(r#""{bare_b}""#))
                    && !text.contains(&format!("'{bare_a}'"))
                    && !text.contains(&format!("'{bare_b}'")),
                "no quoted lexeme: {format}/{full}: {text}"
            );
            if format == "json" {
                let parsed: ExpandJsonExact =
                    serde_json::from_slice(&out.stdout).expect("parse json");
                let ids: Vec<&str> = parsed.variations[0].benchmark.datasets[0].records[0]
                    .hash_ids
                    .iter()
                    .map(|raw| raw.get())
                    .collect();
                assert_eq!(
                    ids,
                    [bare_a, bare_b],
                    "exact bare ids at the records path: {text}"
                );
            } else if format == "yaml" {
                let parsed: ExpandYamlExact =
                    serde_yaml::from_slice(&out.stdout).expect("parse yaml");
                let ids = &parsed.variations[0].benchmark.datasets[0].records[0].hash_ids;
                assert_eq!(
                    ids,
                    &[
                        ExactWideId(bare_a.to_owned()),
                        ExactWideId(bare_b.to_owned())
                    ],
                    "exact bare ids at the records path: {text}"
                );
            } else {
                // Text prints each variation's benchmark as an indented YAML
                // body; de-indent it and apply the same lossless parse.
                let mut bodies: Vec<String> = Vec::new();
                let mut current: Vec<&str> = Vec::new();
                for line in text.lines() {
                    if let Some(body) = line.strip_prefix("    ") {
                        current.push(body);
                    } else if !current.is_empty() {
                        bodies.push(current.join("\n"));
                        current.clear();
                    }
                }
                if !current.is_empty() {
                    bodies.push(current.join("\n"));
                }
                assert_eq!(bodies.len(), 1, "one variation body: {text}");
                let parsed: ExpandBenchmarkExact =
                    serde_yaml::from_str(&bodies[0]).expect("text body is yaml");
                let ids = &parsed.datasets[0].records[0].hash_ids;
                assert_eq!(
                    ids,
                    &[
                        ExactWideId(bare_a.to_owned()),
                        ExactWideId(bare_b.to_owned())
                    ],
                    "exact bare ids at the records path: {text}"
                );
            }
        }
    }
}

/// Every endpoint field the shared schema advertises decodes in camelCase
/// and lowers onto the materialized run.
#[test]
fn endpoint_schema_fields_decode_and_lower_in_camel_case() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    type: chat\n    url: \"http://127.0.0.1:8000\"\n    apiKey: sk-probe\n    headers: {X-Probe: a}\n    http2: true\n    connectionLimit: 100\n    keepaliveTimeout: 60.0\n    maxResponseBodyBytes: 1048576\n    downloadVideoContent: true\n    pollingIntervalSeconds: 0.5\n    readinessPath: /health\n    waitForModelTimeout: 30\n    waitForModelMode: models\n    transport: http\n    template: {body: \"{\\\"x\\\": 1}\", responseField: output}\n    resetKvCache: {timeoutSeconds: 5.0, path: /reset, maxRetrySeconds: 30.0}\n    serverProfiler: {urls: [http://worker:9090], startBody: {num_steps: 5, nested: {keep: 1}}, timeoutSeconds: 7.0, startPath: /start, stopPath: /stop}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("endpoint-camel.yaml", source);
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("decode native expand JSON");
    let endpoint = &expanded["variations"][0]["benchmark"]["endpoint"];
    assert_eq!(endpoint["api_key"], "sk-probe");
    assert_eq!(endpoint["headers"]["X-Probe"], "a");
    assert_eq!(endpoint["http2"], true);
    assert_eq!(endpoint["connection_limit"], 100);
    assert_eq!(endpoint["keepalive_timeout"], 60.0);
    assert_eq!(endpoint["max_response_body_bytes"], 1_048_576);
    assert_eq!(endpoint["download_video_content"], true);
    assert_eq!(endpoint["polling_interval_seconds"], 0.5);
    assert_eq!(endpoint["readiness_path"], "/health");
    assert_eq!(endpoint["wait_for_model_timeout"], 30.0);
    assert_eq!(endpoint["wait_for_model_mode"], "models");
    assert_eq!(endpoint["template"], "{\"x\": 1}");
    assert_eq!(endpoint["response_field"], "output");
    assert_eq!(endpoint["reset_kv_cache"]["timeout_seconds"], 5.0);
    assert_eq!(endpoint["reset_kv_cache"]["path"], "/reset");
    assert_eq!(endpoint["reset_kv_cache"]["max_retry_seconds"], 30.0);
    assert_eq!(
        endpoint["server_profiler"]["urls"],
        serde_json::json!(["http://worker:9090"])
    );
    assert_eq!(endpoint["server_profiler"]["start_body"]["num_steps"], 5);
    assert_eq!(
        endpoint["server_profiler"]["start_body"]["nested"]["keep"],
        1
    );
    assert_eq!(endpoint["server_profiler"]["timeout_seconds"], 7.0);
    assert_eq!(endpoint["server_profiler"]["start_path"], "/start");
    assert_eq!(endpoint["server_profiler"]["stop_path"], "/stop");
}

#[test]
fn endpoint_probe_modes_require_positive_timeout_in_both_spellings() {
    for (timeout_key, mode_key) in [
        ("waitForModelTimeout", "waitForModelMode"),
        ("wait_for_model_timeout", "wait_for_model_mode"),
    ] {
        for mode in ["inference", "models", "both"] {
            for timeout in [None, Some(0), Some(30)] {
                let timeout_field = timeout
                    .map(|timeout| format!(", {timeout_key}: {timeout}"))
                    .unwrap_or_default();
                let source = format!(
                    "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000, {mode_key}: {mode}{timeout_field}}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
                );
                let (_dir, path) = write_config("readiness-mode.yaml", &source);
                let output = expand(&path);
                let accepted = mode == "inference" || timeout.is_some_and(|value| value > 0);
                assert_eq!(output.status.success(), accepted, "{source}: {output:?}");
                if !accepted {
                    assert!(output.stdout.is_empty(), "{output:?}");
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    assert!(
                        stderr.contains("--wait-for-model-mode has no effect unless --wait-for-model-timeout is set to a positive value"),
                        "{stderr}"
                    );
                }
            }
        }
    }
}

/// The same fields decode in snake_case (dual-spelling parity).
#[test]
fn endpoint_schema_fields_accept_snake_case_spellings() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    type: chat\n    url: \"http://127.0.0.1:8000\"\n    api_key: sk-probe\n    headers: {X-Probe: a}\n    http2: true\n    connection_limit: 100\n    keepalive_timeout: 60.0\n    max_response_body_bytes: 1048576\n    download_video_content: true\n    polling_interval_seconds: 0.5\n    readiness_path: /health\n    wait_for_model_timeout: 30\n    wait_for_model_mode: both\n    template: {body: \"{\\\"x\\\": 1}\", response_field: output}\n    reset_kv_cache: {timeout_seconds: 5.0}\n    server_profiler: {urls: [http://worker:9090], start_body: {num_steps: 6}, stop_path: /stop}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("endpoint-snake.yaml", source);
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("decode native expand JSON");
    let endpoint = &expanded["variations"][0]["benchmark"]["endpoint"];
    assert_eq!(endpoint["wait_for_model_timeout"], 30.0);
    assert_eq!(endpoint["wait_for_model_mode"], "both");
    assert_eq!(endpoint["response_field"], "output");
    assert_eq!(endpoint["reset_kv_cache"]["timeout_seconds"], 5.0);
    assert_eq!(
        endpoint["server_profiler"]["urls"],
        serde_json::json!(["http://worker:9090"])
    );
    assert_eq!(endpoint["server_profiler"]["start_body"]["num_steps"], 6);
    assert_eq!(endpoint["server_profiler"]["stop_path"], "/stop");
}

/// `endpoint.dryRun` routes the run onto the analytic `dry_run` transport
/// and needs no endpoint URL.
#[test]
fn endpoint_dry_run_routes_onto_dry_run_transport() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, dryRun: {ttftMs: 12.0, itlMs: 3.0}}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("endpoint-dry-run.yaml", source);
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("decode native expand JSON");
    let transport = &expanded["variations"][0]["benchmark"]["transport"];
    assert_eq!(transport["type"], "dry_run", "{transport}");
    assert_eq!(transport["ttft_ms"], 12.0);
    assert_eq!(transport["itl_ms"], 3.0);

    // The no-URL shape must also clear `config validate`: the wire-level
    // endpoint-profile and server-metrics passes key the same exemption on
    // the dry_run transport, one layer below `expand`.
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");

    let (_dir, path) = write_config(
        "endpoint-dry-run-conflict.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  transport: {type: http}\n  endpoint: {type: chat, dryRun: {}}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("exactly one of benchmark.transport or benchmark.endpoint.dryRun"),
        "{stderr}"
    );
}

/// The endpoint hook policies accept the schema's `false | true | {…}`
/// union.
#[test]
fn endpoint_hook_policies_accept_flag_or_config() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", resetKvCache: true, serverProfiler: false}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("endpoint-hooks.yaml", source);
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("decode native expand JSON");
    let endpoint = &expanded["variations"][0]["benchmark"]["endpoint"];
    assert!(
        endpoint["reset_kv_cache"].is_object(),
        "true selects the wire defaults: {endpoint}"
    );
    assert!(
        endpoint.get("server_profiler").is_none_or(|v| v.is_null()),
        "false keeps the hook disabled: {endpoint}"
    );
}

/// Endpoint-level `transport` admits only the shipped plugin ids and must
/// not contradict `benchmark.transport`.
#[test]
fn endpoint_transport_validates_plugin_id() {
    let (_dir, path) = write_config(
        "transport-unknown.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", transport: grpc}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("must be \"http\" or \"sagemaker\", the shipped transport plugin ids"),
        "{stderr}"
    );

    let (_dir, path) = write_config(
        "transport-contradiction.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  transport: {type: grpc}\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", transport: http}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("contradicts benchmark.transport"),
        "{stderr}"
    );
}

/// Numeric endpoint fields enforce the schema's bounds.
#[test]
fn endpoint_numeric_fields_enforce_schema_bounds() {
    for (name, fragment, expected) in [
        (
            "max-body-zero",
            "maxResponseBodyBytes: 0",
            "endpoint.maxResponseBodyBytes must be positive",
        ),
        (
            "poll-negative",
            "pollingIntervalSeconds: -1",
            "endpoint.pollingIntervalSeconds must be finite and positive",
        ),
        (
            "dry-run-negative",
            "dryRun: {ttftMs: -1}",
            "endpoint.dryRun.ttftMs must be non-negative",
        ),
        (
            "dry-run-kv",
            "dryRun: {kvUtilization: 1.5}",
            "endpoint.dryRun.kvUtilization must be finite and within [0, 1]",
        ),
        (
            "reset-timeout-zero",
            "resetKvCache: {timeoutSeconds: 0}",
            "endpoint.resetKvCache.timeoutSeconds must be finite and positive",
        ),
    ] {
        let source = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint:\n    type: chat\n    url: \"http://127.0.0.1:8000\"\n    {fragment}\n  dataset: {{prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config(&format!("{name}.yaml"), &source);
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected), "{name}: {stderr}");
    }
}

#[test]
fn ttft_slo_without_streaming_is_a_non_fatal_warning() {
    let (_dir, path) = write_config(
        "ttft_slo.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: 100}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(0), "a warning is not fatal");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stderr.contains(
            "Warning: slos.time_to_first_token is set but streaming is disabled. \
             TTFT measurement requires streaming=true."
        ),
        "stderr: {stderr}"
    );
    assert!(
        stdout.contains(&format!(
            "Configuration valid with 1 warning: {}",
            path.display()
        )),
        "stdout: {stdout}"
    );
}

#[test]
fn windows_reserved_phase_names_are_refused() {
    // The oracle refuses Windows-reserved phase-name basenames
    // (name.split(".",1)[0].upper() in CON/PRN/AUX/NUL/
    // COM1-9/LPT1-9) because phase names become artifact path segments.
    // kind is set explicitly so only the missing check can refuse.
    for name in [
        "CON", "con", "PRN", "aux", "NUL", "COM1", "com5", "LPT1", "lpt9",
    ] {
        let source = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases:\n\
\x20   - {{name: {name}, kind: profiling, type: concurrency, requests: 1, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config("windows_reserved.yaml", &source);
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("reserved by Windows"),
            "{name}: stderr: {stderr}"
        );
    }
    // Basename-only match: these must stay valid.
    for name in ["console", "combo", "contact"] {
        let source = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases:\n\
\x20   - {{name: {name}, kind: profiling, type: concurrency, requests: 1, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config("windows_ok.yaml", &source);
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(0), "{name}: {out:?}");
    }
}

#[test]
fn multiple_phase_violations_report_only_the_first_error() {
    // The oracle aggregates every pydantic
    // field error into one ValidationError message (pinned-oracle probe at
    // 62510dc2b: two bad phases -> "2 validation errors for AIPerfConfig"
    // listing both fields); the native validator stops at the first violated
    // invariant (`aiperf_core::config::validate` runs its rules in a
    // fixed order with early return). Both phase names here are
    // pattern-invalid and DISTINCT: an aggregating implementation would print
    // both, so the second name must not appear in the output.
    let source = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases:\n\
\x20   - {name: \"bad name\", kind: profiling, type: concurrency, requests: 1, concurrency: 1}\n\
\x20   - {name: \"also!bad\", kind: profiling, type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("two_violations.yaml", source);
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("'bad name'"),
        "the first violated invariant must be named: {stderr}"
    );
    assert!(
        !stderr.contains("also!bad"),
        "the second phase's violation must not be reported (first-error stop): {stderr}"
    );
}

#[test]
fn phase_names_must_match_the_oracle_pattern() {
    // The oracle's BasePhaseConfig.name carries
    // pattern=^[A-Za-z_][A-Za-z0-9_-]*$ (field-level so it fires
    // ahead of the after-validator group). kind is set explicitly so only the
    // missing pattern check can refuse.
    for name in ["1bad", "bad name", "bad.name", "bad!"] {
        let source = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases:\n\
\x20   - {{name: \"{name}\", kind: profiling, type: concurrency, requests: 1, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config("bad_pattern.yaml", &source);
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{name}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("must match pattern"),
            "{name}: stderr: {stderr}"
        );
    }
    for name in ["profiling", "_x", "A-1_b"] {
        let source = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases:\n\
\x20   - {{name: {name}, kind: profiling, type: concurrency, requests: 1, concurrency: 1}}\n"
        );
        let (_dir, path) = write_config("ok_pattern.yaml", &source);
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(0), "{name}: {out:?}");
    }
}

#[test]
fn ttft_and_itl_slos_without_streaming_are_two_non_fatal_warnings() {
    // The oracle warns for both TTFT and ITL SLOs when streaming is
    // disabled and reports "2 warnings"; native emits both warnings too.
    let (_dir, path) = write_config(
        "ttft_itl_slos.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: 100, inter_token_latency: 50}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(0), "warnings are not fatal");
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stderr.contains(
            "Warning: slos.time_to_first_token is set but streaming is disabled. \
             TTFT measurement requires streaming=true."
        ),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains(
            "Warning: slos.inter_token_latency is set but streaming is disabled. \
             ITL measurement requires streaming=true."
        ),
        "stderr: {stderr}"
    );
    assert!(
        stdout.contains(&format!(
            "Configuration valid with 2 warnings: {}",
            path.display()
        )),
        "stdout: {stdout}"
    );
}

/// The oracle's field-level constraints bind at decode
/// (`ModelItem.name`/`ModelsAdvanced.items` `min_length=1`, `urls` +
/// `_validate_endpoint_boundaries`), ahead of
/// every cross-field validator; the native port enforces the same rules first
/// in the Config-v2 validation pass. The diagnostics name the field path and
/// never echo the authored value — a URL may embed credentials.
#[test]
fn empty_model_and_malformed_urls_are_rejected_without_echoing_values() {
    let (_dir, path) = write_config(
        "empty_model.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: \"\"\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("models.items[0].name must not be empty"),
        "{stderr}"
    );

    let (_dir, path) = write_config(
        "bad_url.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://user:sk-SECRET@host:99999\"}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("endpoint.urls[0] has an invalid port"),
        "{stderr}"
    );
    assert!(
        !stderr.contains("sk-SECRET") && !stdout.contains("sk-SECRET"),
        "value echoed: {out:?}"
    );
}

/// `prefill_concurrency` without streaming is FATAL, not a warning. The
/// warning loop in `validate_config_file` is dead code:
/// `AIPerfConfig.validate_prefill_requires_streaming` is a Pydantic model
/// validator, so `load_config` raises before `validate_config_file` ever
/// reaches the loop. Python exits 1.
#[test]
fn prefill_concurrency_without_streaming_is_fatal() {
    let (_dir, path) = write_config(
        "prefill.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 4, concurrency: 2, prefillConcurrency: 1}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "Python exits 1 for this config");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Phase 'profiling': prefill_concurrency requires endpoint.streaming=true"),
        "stderr: {stderr}"
    );
    assert!(
        !stderr.contains("Warning:"),
        "a fatal config must not be reported as a warning: {stderr}"
    );
}

/// The same check must see the warmup phase. Python iterates every entry of
/// `bench.phases`, which includes the phase synthesized
/// from a `warmup:` block, so a hardcoded `"profiling"` name would miss it.
#[test]
fn warmup_prefill_concurrency_without_streaming_is_fatal() {
    let (_dir, path) = write_config(
        "warmup_prefill.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 warmup: {type: concurrency, requests: 2, concurrency: 1, prefillConcurrency: 1}\n\
\x20 profiling: {type: concurrency, requests: 4, concurrency: 2}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "Python exits 1 for this config");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Phase 'warmup': prefill_concurrency requires endpoint.streaming=true"),
        "stderr: {stderr}"
    );
}

/// An SLO key that names no registered metric is fatal: nothing downstream
/// can ever evaluate it, because a
/// runtime `SloThreshold` carries a built-in `MetricTagId`.
#[test]
fn unknown_slo_metric_names_are_fatal() {
    let (_dir, path) = write_config(
        "unknown_slo.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {not_a_real_metric: 100}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "Python exits 1 for this config");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Unknown SLO metric(s): ['not_a_real_metric']"),
        "stderr: {stderr}"
    );
    assert!(
        stderr.contains("Known tags:") && stderr.contains("time_to_first_token"),
        "the message must list the registered tags: {stderr}"
    );
}

/// A registered SLO metric still validates.
#[test]
fn registered_slo_metric_names_validate() {
    let (_dir, path) = write_config(
        "known_slo.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: 100, request_latency: 500}\n",
    );
    let out = validate(&path);
    assert_eq!(
        out.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A non-numeric SLO threshold is fatal, mirroring the oracle's
/// `SLOsConfig = dict[str, float]` typing. Accepting it silently would let the
/// engine default the whole metrics policy -- SLOs, timeslice, sketch, and
/// steady-state -- at execution time.
#[test]
fn non_numeric_slo_thresholds_are_fatal() {
    let (_dir, path) = write_config(
        "non_numeric_slo.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: \"100ms\"}\n",
    );
    let out = validate(&path);
    assert_eq!(
        out.status.code(),
        Some(1),
        "a non-numeric SLO threshold must be refused"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("time_to_first_token") && stderr.contains("must be a number"),
        "stderr: {stderr}"
    );
}

/// Python's `validate_config_file` computes warnings from the base config it
/// loaded -- never from expanded sweep cells. A sweep that varies
/// `endpoint.streaming` therefore reports no TTFT warning,
/// because the base config has streaming enabled; unioning the warnings of
/// every variation would manufacture a finding the file does not carry.
#[test]
fn findings_come_from_the_base_config_not_from_sweep_variations() {
    let (_dir, path) = write_config(
        "sweep_findings.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: 100}\n\
sweep:\n\
\x20 type: grid\n\
\x20 parameters:\n\
\x20   endpoint.streaming: [true, false]\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(0));
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stderr.contains("Warning:"),
        "the base config has streaming enabled: {stderr}"
    );
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "stdout: {stdout}"
    );
    assert!(
        !stdout.contains("deferred until execution:"),
        "finite sweep coordinates must be validated: {stdout}"
    );
}

/// Adaptive points are selected from measurements, so static validation can
/// validate their envelope and search space but cannot validate a generated run.
/// That is the whole oracle scope: `run_validate` validates through
/// `validate_config_file` (loaded config plus sweep plan shape) and prints
/// `Configuration valid` (verified at the pinned oracle ea6756d171, exit 0), so
/// this document must exit 0 too.
#[test]
fn a_valid_adaptive_search_sweep_validates() {
    let (_dir, path) = write_config(
        "adaptive.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 search_space:\n\
\x20   - {path: concurrency, lo: 1, hi: 16, kind: int}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
\x20 max_iterations: 20\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "stdout: {stdout}"
    );
    assert!(
        !stderr.contains("cannot statically validate"),
        "stderr: {stderr}"
    );
}

/// `config expand` on an `adaptive_search` sweep reports only its
/// no-static-expansion notice and exits 2 (verified at the pinned oracle
/// ea6756d171). It must not print the `config validate` success sentence: the
/// expand arm reuses the validation pipeline to surface fatal config errors,
/// not to report a valid configuration.
#[test]
fn config_expand_adaptive_search_reports_only_the_no_expansion_notice() {
    let (_dir, path) = write_config(
        "adaptive_expand.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 search_space:\n\
\x20   - {path: concurrency, lo: 1, hi: 16, kind: int}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
\x20 max_iterations: 20\n",
    );
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "expand", &path.to_string_lossy()])
    .output()
    .expect("run aiperf config expand");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(2), "stderr: {stderr}");
    assert!(stdout.is_empty(), "stdout: {stdout}");
    assert!(
        stderr.contains("no static expansion is available"),
        "stderr: {stderr}"
    );
    assert!(!stderr.contains("Configuration valid"), "stderr: {stderr}");
}

/// `--show-env` is a native-only extension (the oracle's `config validate` has
/// no such flag). Now that a valid `adaptive_search` config is not refused, the
/// flag must reach the overlay report: the success sentence first, then the
/// environment overlay dump, exit 0.
#[test]
fn config_validate_show_env_reaches_the_overlay_report_for_adaptive_search() {
    let (_dir, path) = write_config(
        "adaptive_show_env.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 search_space:\n\
\x20   - {path: concurrency, lo: 1, hi: 16, kind: int}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
\x20 max_iterations: 20\n",
    );
    let out = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy(), "--show-env"])
    .output()
    .expect("run aiperf config validate --show-env");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    let valid = format!("Configuration valid: {}", path.display());
    let overlay = "# Config-v2 environment overlay fields";
    let valid_at = stdout.find(&valid).expect("success sentence in stdout");
    let overlay_at = stdout.find(overlay).expect("overlay header in stdout");
    assert!(
        valid_at < overlay_at,
        "the success sentence must precede the overlay report: {stdout}"
    );
}

/// The oracle's `validate_config_file` computes warnings from the loaded base
/// config regardless of sweep type, so an `adaptive_search` document with a
/// TTFT SLO and streaming disabled reports the warning and the
/// `Configuration valid with 1 warning` sentence, exit 0 (verified at the
/// pinned oracle ea6756d171).
#[test]
fn a_valid_adaptive_search_sweep_still_reports_base_config_warnings() {
    let (_dir, path) = write_config(
        "adaptive_warn.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: 100}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 search_space:\n\
\x20   - {path: concurrency, lo: 1, hi: 16, kind: int}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
\x20 max_iterations: 20\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(
        stderr.contains(
            "slos.time_to_first_token is set but streaming is disabled. TTFT measurement requires streaming=true."
        ),
        "stderr: {stderr}"
    );
    assert!(
        stdout.contains(&format!(
            "Configuration valid with 1 warning: {}",
            path.display()
        )),
        "stdout: {stdout}"
    );
}

#[test]
fn rich_canonical_adaptive_search_validates() {
    let (_dir, path) = write_config(
        "rich_adaptive.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: optuna\n\
\x20 max_iterations: 12\n\
\x20 nInitialPoints: 4\n\
\x20 plateau_window: 6\n\
\x20 plateauThreshold: 0.02\n\
\x20 improvement_patience: 7\n\
\x20 optuna_sampler: botorch\n\
\x20 optunaAcquisition: qlognehvi\n\
\x20 optuna_terminator: emmr\n\
\x20 objectivePooling: pooled\n\
\x20 constraint_mode: eic\n\
\x20 cooldownSeconds: 0\n\
\x20 postProcess: {handler: curve, params: {}, outputFilename: curve.json}\n\
\x20 recipeName: canonical-rich\n\
\x20 monotonicStabilityTrials: 3\n\
\x20 slaReplicates: 2\n\
\x20 slaPrecision: tight\n\
\x20 slaWarmupSeconds: 1.5\n\
\x20 searchSpace:\n\
\x20   - {path: concurrency, lo: 1, hi: 128, kind: int, prior: log-uniform}\n\
\x20   - {path: duration, lo: 1.0, hi: 3.0}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, direction: maximize, threshold: 100.0}\n\
\x20   - {metric: time_to_first_token, stat: p95, direction: minimize, threshold: 250.0}\n\
\x20 outcome_constraints:\n\
\x20   - {metric: request_error_rate, op: \"<=\", bound: 0.01}\n\
\x20   - {metric: request_throughput, op: \"==\", bound: 42.0}\n",
    );

    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "{stdout}"
    );
    assert!(!stderr.contains("unknown field"), "{stderr}");
}

/// Grid, zip and scenario sweeps inherit the oracle's `_SweepBase` control
/// block (`config.py`). `aiperf config validate`
/// must accept a well-formed block and refuse a malformed one at validation,
/// instead of accepting the block and having `aiperf profile` drop it at
/// aggregation time.
#[test]
fn static_sweep_validates_the_shared_control_block() {
    let config = |sweep_type: &str, tail: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: {sweep_type}\n\
{tail}"
        )
    };
    let grid = "\x20 parameters: {concurrency: [1, 2]}\n";
    let scenarios = "\x20 runs:\n\
\x20   - name: one\n\
\x20     benchmark: {phases: {type: concurrency, concurrency: 1, requests: 1}}\n";

    // The QMC sweeps carry their own allow-list (their sampling fields), so the
    // static-sweep allow-list must not reach them. That exemption is pinned
    // end-to-end by `config_authoring_wave::config_validate_checks_qmc_cells_and_keeps_sampling_warnings`,
    // which installs the SciPy helper fixture a QMC validation materializes
    // through; asserting it here would need the same fixture for no extra
    // coverage.

    for (sweep_type, tail) in [("grid", grid), ("zip", grid), ("scenarios", scenarios)] {
        let (_dir, path) = write_config(
            "static-controls.yaml",
            &config(
                sweep_type,
                &format!(
                    "{tail}\x20 slaFilters:\n\
\x20   - {{metricTag: request_latency, stat: p99, op: lt, threshold: 250.0}}\n\
\x20 iterationOrder: independent\n\
\x20 sameSeed: true\n\
\x20 cooldownSeconds: 1.5\n"
                ),
            ),
        );
        let out = validate(&path);
        assert!(
            out.status.success(),
            "{sweep_type}: {}",
            String::from_utf8_lossy(&out.stderr)
        );

        // A malformed `slaFilters` block is refused at validation, naming the
        // owning sweep, rather than silently ignored.
        let (_dir, path) = write_config(
            "static-controls-bad.yaml",
            &config(sweep_type, &format!("{tail}\x20 slaFilters: not-a-list\n")),
        );
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{sweep_type}: {stderr}");
        assert!(
            stderr.contains("sweep slaFilters must be an array"),
            "{sweep_type}: {stderr}"
        );

        // A misspelled control key is refused, as the oracle's
        // `extra="forbid"` sweep models refuse it, instead of being silently
        // accepted and ignored.
        let (_dir, path) = write_config(
            "static-controls-typo.yaml",
            &config(
                sweep_type,
                &format!(
                    "{tail}\x20 slaFilter:\n\
\x20   - {{metricTag: request_latency, stat: p99, op: lt, threshold: 250.0}}\n"
                ),
            ),
        );
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{sweep_type}: {stderr}");
        assert!(
            stderr.contains("unknown field \"slaFilter\""),
            "{sweep_type}: {stderr}"
        );
    }
}

/// Smooth-isotonic replicates run in the numerical policy, and native proposal
/// materialization applies precision and excluded warmup phases. The monotonic
/// stability window and knobs that are inert for another planner remain accepted.
#[test]
fn adaptive_search_accepts_sla_search_knobs() {
    let config = |planner: &str, knob: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: {planner}\n\
\x20 max_iterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: concurrency, lo: 1, hi: 128, kind: int}}\n\
\x20 objectives:\n\
\x20   - {{metric: output_token_throughput, direction: maximize}}\n\
\x20 slaFilters:\n\
\x20   - {{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}\n\
{knob}"
        )
    };

    for (planner, knob) in [
        ("smooth_isotonic", "  slaReplicates: 2"),
        ("smooth_isotonic", "  slaPrecision: tight"),
        ("smooth_isotonic", "  slaWarmupSeconds: 1.5"),
        ("smooth_isotonic", "  slaReplicates: 0"),
        ("smooth_isotonic", "  slaPrecision: normal"),
        ("smooth_isotonic", "  slaWarmupSeconds: null"),
        // The oracle's explicit no-warmup opt-out disables injection.
        ("smooth_isotonic", "  slaWarmupSeconds: 0"),
        ("monotonic_sla", "  monotonicStabilityTrials: 2"),
        // The private monotonic policy honors the per-point stability window,
        // so a non-default size is accepted rather than refused as inert.
        ("monotonic_sla", "  monotonicStabilityTrials: 3"),
        ("optuna", "  slaReplicates: 2"),
    ] {
        let (_dir, path) = write_config("sla_knob_default.yaml", &config(planner, knob));
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{planner} {knob}: {stderr}");
        assert!(
            stdout.contains(&format!("Configuration valid: {}", path.display())),
            "{planner} {knob}: {stdout}"
        );
    }
}

/// The smooth-isotonic phase machine doubles the swept value and probes
/// integer lattice points, so a real-valued axis has no defined probe sequence.
/// The oracle refuses it at construction; native refuses it at validation,
/// naming the requirement.
#[test]
fn adaptive_search_smooth_isotonic_requires_an_integer_dimension() {
    let config = |kind: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{name: profiling, type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: smooth_isotonic\n\
\x20 max_iterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: phases.profiling.duration, lo: 1, hi: 128, kind: {kind}}}\n\
\x20 objectives:\n\
\x20   - {{metric: output_token_throughput, direction: maximize}}\n\
\x20 slaFilters:\n\
\x20   - {{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}\n"
        )
    };

    let (_dir, path) = write_config("smooth_real_axis.yaml", &config("real"));
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("adaptive_search smooth_isotonic requires one integer dimension"),
        "{stderr}"
    );
}

/// The private planner shim's `_ScipyPolicy.__init__` requires exactly one
/// objective and exactly one dimension for every planner it backs. Native
/// reaches that policy for `smooth_isotonic` and `monotonic_sla`, and refuses
/// both arity violations at validation, naming the requirement, with an exit-1
/// config error rather than a valid report, so the shape cannot pass
/// `config validate` and fail later at the helper boundary. The one-objective/
/// one-dimension shape is accepted. This is a native-only early failure, not
/// oracle parity: the oracle admits both shapes at validation and rejects them
/// later at construction.
#[test]
fn adaptive_search_sla_planners_require_one_objective_and_one_dimension() {
    let config = |planner: &str, search_space: &str, objectives: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: {planner}\n\
\x20 maxIterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
{search_space}\
\x20 objectives:\n\
{objectives}\
\x20 slaFilters:\n\
\x20   - {{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}\n"
        )
    };
    let one_dimension = "\x20   - {path: concurrency, lo: 1, hi: 128, kind: int}\n";
    let two_dimensions = "\x20   - {path: concurrency, lo: 1, hi: 128, kind: int}\n\
\x20   - {path: phases.profiling.requests, lo: 1, hi: 128, kind: int}\n";
    let one_objective = "\x20   - {metric: output_token_throughput, direction: maximize}\n";
    let two_objectives = "\x20   - {metric: output_token_throughput, direction: maximize}\n\
\x20   - {metric: request_throughput, direction: maximize}\n";

    for planner in ["smooth_isotonic", "monotonic_sla"] {
        // Two objectives: refused at validation, naming the requirement.
        let (_dir, path) = write_config(
            "arity_two_objectives.yaml",
            &config(planner, one_dimension, two_objectives),
        );
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{planner}: {stderr}");
        assert!(
            stderr.contains(&format!("{planner} requires exactly one objective")),
            "{planner}: {stderr}"
        );

        // Two dimensions: refused at validation, naming the requirement.
        let (_dir, path) = write_config(
            "arity_two_dimensions.yaml",
            &config(planner, two_dimensions, one_objective),
        );
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{planner}: {stderr}");
        assert!(
            stderr.contains(&format!("{planner} requires exactly one dimension")),
            "{planner}: {stderr}"
        );

        // The accepted shape is unchanged: validation passes and the config
        // reports valid (exit 0).
        let (_dir, path) = write_config(
            "arity_one_each.yaml",
            &config(planner, one_dimension, one_objective),
        );
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{planner}: {stderr}");
        assert!(
            stdout.contains(&format!("Configuration valid: {}", path.display())),
            "{planner}: {stdout}"
        );
    }
}

/// Python AIPerf parity: its `monotonic_sla` and `smooth_isotonic`
/// planners refuse a real-valued dimension at construction
/// (`aiperf@62510dc2b:src/aiperf/orchestrator/search_planner/monotonic.py:156-161`,
/// `.../smooth_isotonic.py:118-123`). A dimension that omits `kind` (the
/// Config-v2 default is `real`) is refused at validation, naming the planner
/// and the offending kind/path. `multi_tier` enforces the same requirement
/// through its `slaTiers` block.
#[test]
fn adaptive_search_sla_planners_require_an_integer_dimension() {
    let config = |planner: &str, kind: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: {planner}\n\
\x20 maxIterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: phases.profiling.duration, lo: 1, hi: 128, kind: {kind}}}\n\
\x20 objectives:\n\
\x20   - {{metric: output_token_throughput, direction: maximize}}\n\
\x20 slaFilters:\n\
\x20   - {{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}\n"
        )
    };

    for planner in ["smooth_isotonic", "monotonic_sla"] {
        let (_dir, path) = write_config("kind_real.yaml", &config(planner, "real"));
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{planner}: {stderr}");
        assert!(
            stderr.contains(&format!(
                "{planner} supports kind='int' dimensions only; got kind=\"real\""
            )),
            "{planner}: {stderr}"
        );

        // The integer dimension is accepted and the document validates: the
        // oracle's `validate_config_file` checks the loaded config and the
        // sweep plan shape, and never expands an adaptive sweep.
        let (_dir, path) = write_config("kind_int.yaml", &config(planner, "int"));
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{planner}: {stderr}");
        assert!(
            stdout.contains(&format!("Configuration valid: {}", path.display())),
            "{planner}: {stdout}"
        );
    }
}

/// Oracle parity: the oracle's `SearchSpaceDimension.path` accepts any
/// dotted `BenchmarkConfig` path and only refuses structurally unusable
/// spellings and paths that target the document envelope
/// (`aiperf@62510dc2b:src/aiperf/config/loader/dotted_path.py:55-103`).
/// The path need not name one of native's declared sweep axes: a path outside
/// that table passes validation and lowers generically; the envelope refusals
/// keep the oracle's messages.
#[test]
fn adaptive_search_accepts_any_body_rooted_dotted_path() {
    let config = |path: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 maxIterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: {path}, lo: 1, hi: 100, kind: real}}\n\
\x20 objectives:\n\
\x20   - {{metric: output_token_throughput, direction: maximize}}\n"
        )
    };

    // A body-rooted dotted path that names no declared axis is accepted: the
    // oracle's `validate_config_file` validates the loaded config and the
    // sweep plan shape, not the generated points, so it prints
    // `Configuration valid` and exits 0.
    for path in [
        "phases.profiling.rate_ramp",
        "phases.profiling.cancellation.rate",
    ] {
        let (_dir, config_path) = write_config("non_axis_path.yaml", &config(path));
        let out = validate(&config_path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{path}: {stderr}");
        assert!(
            stdout.contains(&format!("Configuration valid: {}", config_path.display())),
            "{path}: {stdout}"
        );
    }

    // The envelope refusals the oracle's validator applies are unchanged.
    for (path, message) in [
        (
            "benchmark.phases.profiling.rate",
            "must not include the redundant 'benchmark.' prefix",
        ),
        ("sweep.parameters", "targets the sweep config itself"),
        (
            "multi_run.num_runs",
            "targets non-sweepable top-level field",
        ),
        ("random_seed", "targets non-sweepable top-level field"),
    ] {
        let (_dir, config_path) = write_config("envelope_path.yaml", &config(path));
        let out = validate(&config_path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{path}: {stderr}");
        assert!(stderr.contains(message), "{path}: {stderr}");
    }
}

/// The same shim `_ScipyPolicy.__init__` that requires exactly one
/// objective for `smooth_isotonic` and `monotonic_boundary` requires it for
/// `multi_tier` too, unconditionally.
/// Two or more `slaTiers` resolve to the multi-tier planner whatever the
/// authored `planner` is, so this is the shape an authored
/// `bayesian`/`optuna` takes, so its objective arity is checked at validation:
/// a two-objective tiered sweep is refused, naming the resolved planner, with
/// an exit-1 config error. This is native-only strictness, not oracle parity,
/// and unlike the sibling pair the oracle never rejects it --
/// `MultiTierPlanner.__init__` never checks the objective count and silently
/// uses `objectives[0]`.
#[test]
fn config_validate_multi_tier_requires_one_objective() {
    let config = |planner: &str, objectives: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: {planner}\n\
\x20 max_iterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: concurrency, lo: 1, hi: 128, kind: int}}\n\
\x20 objectives:\n\
{objectives}\
\x20 slaTiers:\n\
\x20   - {{label: preferred, orderingRank: 0, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 100.0}}]}}\n\
\x20   - {{label: acceptable, orderingRank: 1, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}]}}\n"
        )
    };
    let one_objective = "\x20   - {metric: output_token_throughput, direction: maximize}\n";
    let two_objectives = "\x20   - {metric: output_token_throughput, direction: maximize}\n\
\x20   - {metric: request_throughput, direction: maximize}\n";

    // Two tiers resolve to `multi_tier` whatever the authored name is, so the
    // refusal names `multi_tier` for the shapes that reach it. An authored
    // `smooth_isotonic`/`monotonic_sla` is refused earlier by the
    // one-objective/one-dimension arity check, which names the authored planner instead.
    for planner in ["bayesian", "optuna"] {
        let (_dir, path) = write_config(
            "multi_tier_two_objectives.yaml",
            &config(planner, two_objectives),
        );
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{planner}: {stderr}");
        assert!(
            stderr.contains("multi_tier requires exactly one objective"),
            "{planner}: {stderr}"
        );
    }

    // The accepted shape is unchanged: one objective, one integer dimension.
    // Validation passes and the config reports valid (exit 0).
    let (_dir, path) = write_config(
        "multi_tier_one_objective.yaml",
        &config("bayesian", one_objective),
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{stderr}");
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "{stdout}"
    );
}

/// Multi-tier consumes precision and warmup through the same native proposal
/// mutator, even when tiers make an authored `bayesian` planner resolve to the
/// multi-tier policy. Replicates and monotonic stability remain planner-inert.
#[test]
fn adaptive_search_accepts_sla_search_knobs_under_multi_tier() {
    let config = |knob: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 max_iterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: concurrency, lo: 1, hi: 128, kind: int}}\n\
\x20 objectives:\n\
\x20   - {{metric: output_token_throughput, direction: maximize}}\n\
\x20 slaTiers:\n\
\x20   - {{label: preferred, orderingRank: 0, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 100.0}}]}}\n\
\x20   - {{label: acceptable, orderingRank: 1, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}]}}\n\
{knob}"
        )
    };

    for knob in [
        "  slaPrecision: tight",
        "  slaWarmupSeconds: 1.5",
        "  slaReplicates: 2",
        "  monotonicStabilityTrials: 3",
        "  slaPrecision: normal",
        "  slaWarmupSeconds: 0",
    ] {
        let (_dir, path) = write_config("sla_knob_multi_tier_default.yaml", &config(knob));
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{knob}: {stderr}");
        assert!(
            stdout.contains(&format!("Configuration valid: {}", path.display())),
            "{knob}: {stdout}"
        );
    }
}

/// `aiperf config validate` selects the multi-tier planner by tier
/// count, matching the oracle's `build_search_planner`.
/// Every published planner name is accepted with two tiers, the authored
/// `multi_tier` name is refused (the oracle's `SearchPlannerType` is
/// `bayesian | monotonic_sla | optuna | smooth_isotonic`, and the published
/// `aiperf-config.schema.json` `$defs.SearchPlannerType`
/// enum names the same four), and a single tier is refused by the `slaTiers`
/// 2..=10 bound (the private planner shim refuses `planner_config.tiers < 2`).
#[test]
fn config_validate_selects_multi_tier_by_tier_count() {
    let config = |planner: &str, tiers: &str| {
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, requests: 1, concurrency: 1}}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: {planner}\n\
\x20 max_iterations: 12\n\
\x20 nInitialPoints: 1\n\
\x20 searchSpace:\n\
\x20   - {{path: concurrency, lo: 1, hi: 128, kind: int}}\n\
\x20 objectives:\n\
\x20   - {{metric: output_token_throughput, direction: maximize}}\n\
{tiers}"
        )
    };
    let tier = |label: &str, rank: u32| {
        format!(
            "\x20   - {{label: {label}, orderingRank: {rank}, filters: [{{metric_tag: time_to_first_token, stat: p95, op: le, threshold: 200.0}}]}}\n"
        )
    };
    let two_tiers = format!(
        "\x20 slaTiers:\n{}{}",
        tier("preferred", 0),
        tier("acceptable", 1)
    );

    // Every published planner name with two tiers is accepted: the config
    // reports valid (exit 0) rather than a planner requirement (exit 1).
    for planner in ["bayesian", "optuna", "monotonic_sla", "smooth_isotonic"] {
        let name = format!("tiered_{planner}.yaml");
        let (_dir, path) = write_config(&name, &config(planner, &two_tiers));
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert_eq!(out.status.code(), Some(0), "{planner}: {stderr}");
        assert!(
            stdout.contains(&format!("Configuration valid: {}", path.display())),
            "{planner}: {stdout}"
        );
    }

    // The authored `multi_tier` name is refused with or without tiers.
    for (name, tiers) in [
        ("authored_multi_tier_zero.yaml", String::new()),
        ("authored_multi_tier_two.yaml", two_tiers.clone()),
    ] {
        let (_dir, path) = write_config(name, &config("multi_tier", &tiers));
        let out = validate(&path);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1), "{name}: {stderr}");
        assert!(
            stderr.contains(
                "adaptive_search planner must be bayesian, monotonic_sla, smooth_isotonic, \
                 or optuna"
            ),
            "{name}: {stderr}"
        );
    }

    // One tier is refused by the `slaTiers` 2..=10 bound.
    let (_dir, path) = write_config(
        "tiered_one.yaml",
        &config("bayesian", &format!("\x20 slaTiers:\n{}", tier("only", 0))),
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("slaTiers must contain between 2 and 10 tiers"),
        "{stderr}"
    );
}

/// The `adaptive_search` block is typed on both implementations, so a
/// malformed one is a config error rather than a valid report.
/// Verified: `.venv/bin/aiperf-python config validate` on
/// `sweep: {type: adaptive_search, totally: bogus}` reports the three missing
/// required fields plus `Extra inputs are not permitted` and exits 1.
#[test]
fn a_structurally_invalid_adaptive_search_block_fails_validate() {
    let (_dir, path) = write_config(
        "adaptive_bogus.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 totally: bogus\n",
    );
    let out = validate(&path);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stdout: {stdout}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
    assert!(stderr.contains("totally"), "the unknown key: {stderr}");
    assert!(
        stderr.contains("searchSpace") && stderr.contains("max_iterations"),
        "the missing required fields: {stderr}"
    );
}

/// A whole-config Jinja failure is reported as the template error it is, not
/// blamed on the sweep type. The variable here is defined by no `variables:`
/// block and installed by no sweep parameter, so every cell fails to render;
/// Python reports `Jinja2 template error at 'benchmark.model':
/// 'undefined_from_sweep_cell' is undefined` (verified, exit 1).
#[test]
fn a_failing_jinja_render_reports_the_template_error_not_the_sweep_type() {
    let (_dir, path) = write_config(
        "jinja_render_error.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: \"m-{{ undefined_from_sweep_cell }}\"\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: grid\n\
\x20 parameters:\n\
\x20   phases.profiling.concurrency: [1, 2]\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("undefined_from_sweep_cell"),
        "the Jinja failure names the undefined variable: {stderr}"
    );
    assert!(
        !stderr.contains("unknown sweep type"),
        "the render error must preempt the sweep parse: {stderr}"
    );
}

/// The benchmark body of an `adaptive_search` config must still be validated:
/// the sweep must not short-circuit the body check.
#[test]
fn an_invalid_adaptive_search_body_still_fails_validate() {
    let (_dir, path) = write_config(
        "adaptive_invalid.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: [1, 2, 4]}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 search_space:\n\
\x20   - {path: concurrency, lo: 1, hi: 16, kind: int}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
\x20 max_iterations: 20\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
}

#[test]
fn config_validate_applies_adaptive_field_bounds_to_named_yaml_phases() {
    let (_dir, path) = write_config(
        "adaptive_named_rate_series.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {name: measured, kind: profiling, type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 search_space:\n\
\x20   - {path: phases.measured.rate_series, lo: 1, hi: 10, kind: real}\n\
\x20 objectives:\n\
\x20   - {metric: output_token_throughput, stat: avg, direction: maximize}\n\
\x20 max_iterations: 20\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("search-space dim 'phases.measured.rate_series': rate_series is a piecewise-linear rate schedule, not a valid adaptive-search dimension."),
        "{stderr}"
    );
}

/// A templated `sweep.type:` is refused, in the words `profile` refuses it
/// in. `profile` parses the RAW `sweep:` block, so `type: "{{ kind }}"` exits
/// 1 at run time; green-lighting it here is the failure `slo_errors` exists
/// to prevent. Python instead pops the sweep from the PRE-Jinja envelope
/// and compares `type` literally, so it reports `Configuration valid` for
/// a file whose sweep it has silently dropped (verified, exit 0).
#[test]
fn a_jinja_templated_sweep_type_is_refused_the_way_profile_refuses_it() {
    let (_dir, path) = write_config(
        "jinja_sweep.yaml",
        "schemaVersion: \"2.0\"\n\
variables:\n\
\x20 kind: grid\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: \"{{ kind }}\"\n\
\x20 parameters:\n\
\x20   phases.profiling.concurrency: [1, 2]\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(1), "stderr: {stderr}");
    assert!(
        stderr.contains("unknown sweep type \"{{ kind }}\""),
        "{stderr}"
    );
    assert_eq!(stdout, "", "nothing may be reported valid: {stdout}");
}

/// A `benchmark` body template resolved by a swept `variables.` value
/// validates: rendering is per variation, so a cell's Jinja may name a
/// parameter the expander installs. `profile --config` runs this file's two
/// variations (verified against the built binary), so refusing it here would
/// be a false negative. Python renders the whole envelope at load and exits 1
/// with `'variables' is undefined` (verified) -- a deliberate divergence.
#[test]
fn a_body_template_fed_by_a_swept_variable_validates() {
    let (_dir, path) = write_config(
        "swept_variable_body.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: \"{{ variables.model_choice }}\"\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
sweep:\n\
\x20 type: grid\n\
\x20 parameters:\n\
\x20   variables.model_choice: [gpt2, gpt2-medium]\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
    assert!(
        stdout.starts_with(&format!("Configuration valid: {}", path.display())),
        "{stdout}"
    );
}

/// The SLO pre-flight must accept exactly what `resolve_slos`
/// (`aiperf_engine::phase::execute::dataset_build`) accepts: a catalog
/// tag that is `MetricType::Record` and not `NO_INDIVIDUAL_RECORDS`.
/// `benchmark_duration` is a catalog tag, so a bare registry-membership check
/// admits it at validate time and the run then dies with
/// `SLO metric "benchmark_duration" does not produce one value per request`
/// (verified against the built binary). A pre-flight that green-lights a
/// config the runtime refuses is worse than no pre-flight.
#[test]
fn an_slo_the_runtime_cannot_evaluate_is_refused_at_validate_time() {
    let (_dir, path) = write_config(
        "slo_aggregate.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {benchmark_duration: 5000}\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "stdout+stderr: {stderr}");
    assert!(
        stderr.contains("benchmark_duration") && stderr.contains("one value per request"),
        "{stderr}"
    );
}

/// Per-request SLO metrics must validate: the record-and-not-aggregate gate
/// must not refuse the metrics goodput is actually built on.
#[test]
fn per_request_slo_metrics_still_validate() {
    let (_dir, path) = write_config(
        "slo_record.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n\
\x20 slos: {time_to_first_token: 100, request_latency: 2000}\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(0), "stderr: {stderr}");
}

/// The envelope the malformed-sweep cases below append their own `sweep:`
/// block to.
const BASE: &str = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 1, concurrency: 1}\n";

/// `validate` is the pre-flight for `expand`/`profile`, so it must refuse the
/// same malformed `sweep:` blocks they do. Python exits 1 on all five
/// (discriminator-tag mismatch for a non-string `type:`, `union_tag_not_found`
/// for an absent one, `Input should be a valid dictionary` for a non-mapping
/// `sweep:`); reporting them valid is a green pre-flight for a config Python
/// rejects.
#[test]
fn a_malformed_sweep_block_is_not_reported_valid() {
    for (name, block) in [
        (
            "type_int",
            "sweep: {type: 5, parameters: {phases.profiling.concurrency: [1, 2]}}\n",
        ),
        (
            "type_null",
            "sweep: {type: null, parameters: {phases.profiling.concurrency: [1, 2]}}\n",
        ),
        (
            "type_absent",
            "sweep: {parameters: {phases.profiling.concurrency: [1, 2]}}\n",
        ),
        ("sweep_list", "sweep: [{type: grid}]\n"),
        ("sweep_str", "sweep: \"grid\"\n"),
    ] {
        let (_dir, path) = write_config(&format!("{name}.yaml"), &format!("{BASE}{block}"));
        let out = validate(&path);
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{name}: stdout={stdout} stderr={stderr}"
        );
        assert!(
            !stdout.contains("Configuration valid"),
            "{name} reported valid: {stdout}"
        );
        assert!(stderr.contains("sweep"), "{name}: {stderr}");
    }
}

/// An `adaptive_search` block whose omitted `n_initial_points` takes Python's
/// default of 5 above `max_iterations: 4` is malformed, not merely
/// unrunnable: the shape error is the report, not the this-binary-cannot-run
/// notice.
#[test]
fn an_omitted_n_initial_points_is_checked_against_pythons_default() {
    let (_dir, path) = write_config(
        "bo_default_points.yaml",
        &format!(
            "{BASE}sweep:\n\
\x20 type: adaptive_search\n\
\x20 planner: bayesian\n\
\x20 maxIterations: 4\n\
\x20 search_space:\n\
\x20   - path: phases.profiling.concurrency\n\
\x20     lo: 1\n\
\x20     hi: 8\n\
\x20 objectives:\n\
\x20   - metric: request_throughput\n\
\x20     direction: maximize\n"
        ),
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("n_initial_points") && stderr.contains("max_iterations (4)"),
        "{stderr}"
    );
}

/// Every diagnostic under the `aiperf: config invalid` header is indented,
/// including the second and later lines of a finding that reports one line per
/// offending phase. `prefill_errors` joins its per-phase lines into one
/// `anyhow::Error`, so indenting only the error's first line left the rest
/// flush against the margin and indistinguishable from a new header. The
/// full-cause-chain layout keeps that rule: the header line carries
/// the outer context, each cause's first line follows `caused by:`, and a
/// cause's continuation lines stay indented.
#[test]
fn every_diagnostic_line_is_indented_under_the_header() {
    let (_dir, path) = write_config(
        "two_prefill_phases.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases:\n\
\x20   - {name: warmup, type: concurrency, requests: 1, concurrency: 4, prefillConcurrency: 2}\n\
\x20   - {name: profiling, type: concurrency, requests: 1, concurrency: 4, prefillConcurrency: 2}\n",
    );
    let out = validate(&path);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    let mut lines = stderr.lines();
    let header = lines.next().unwrap_or_default();
    assert!(
        header.starts_with("aiperf: config invalid: "),
        "the header carries the outer context (the config path): {stderr}"
    );
    let diagnostics: Vec<&str> = lines.filter(|line| !line.is_empty()).collect();
    assert_eq!(diagnostics.len(), 2, "{stderr}");
    for line in &diagnostics {
        assert!(
            line.starts_with("  ") && line.contains("Phase '"),
            "diagnostic is not indented under the header: {stderr}"
        );
    }
}

// `dataset_streams`/`shadow_replay` are YAML-only native-streaming blocks with
// **no `AIPerfConfig` field at all** (the Python dataset-stream implementation
// is absent, the same documented, tracked gap the Python oracle
// names for these two keys), so there is no live subject to validate
// here. `StreamingReliabilityPolicyV2` cases that build the policy directly
// live in `aiperf_workloads::input::streaming_policy`'s test module. This file keeps
// the one case with a present subject: a non-streaming config still
// validates and reports its deferred checks.
#[test]
fn config_validate_succeeds_and_lists_deferred_checks() {
    let (_dir, path) = write_config(
        "minimal_deferred.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: my-model\n\
\x20 endpoint: {type: chat, url: \"127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, requests: 10, concurrency: 1}\n",
    );
    let out = validate(&path);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "stdout: {stdout}");
    assert!(
        stdout.contains(&format!("Configuration valid: {}", path.display())),
        "stdout: {stdout}"
    );
}

/// `cache create` and `cache restore` load and statically validate the same
/// Config-v2 path; an env-substituted credential must not reach stderr.
#[test]
fn cache_commands_scrub_environment_credentials() {
    let secret = "db-password-secret-cache-7";
    // The tokenizer derives from the model name, so the
    // fixture pins `builtin` explicitly — otherwise `model: m` reaches the
    // network tokenizer resolver and fails for the wrong reason.
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  tokenizer: {name: builtin}\n  endpoint: {type: chat, url: \"ftp://user:${DB_PASSWORD}@127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (dir, path) = write_config("cache-secret.yaml", source);
    // `restore` reads the archive before the config, so it needs a real one.
    let clean = dir.path().join("clean.yaml");
    std::fs::write(
        &clean,
        source.replace("ftp://user:${DB_PASSWORD}@", "http://"),
    )
    .expect("write clean config");
    let archive = dir.path().join("prepared.tar.zst");
    let created = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["cache", "create", "--config"])
    .arg(&clean)
    .arg("--output")
    .arg(&archive)
    .output()
    .expect("create clean archive");
    assert_eq!(created.status.code(), Some(0), "{created:?}");
    for args in [
        vec![
            "cache".to_owned(),
            "create".to_owned(),
            "--config".to_owned(),
            path.to_string_lossy().into_owned(),
            "--output".to_owned(),
            archive.to_string_lossy().into_owned(),
        ],
        vec![
            "cache".to_owned(),
            "restore".to_owned(),
            "--archive".to_owned(),
            archive.to_string_lossy().into_owned(),
            "--config".to_owned(),
            path.to_string_lossy().into_owned(),
        ],
    ] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(&args)
        .env("DB_PASSWORD", secret)
        .output()
        .expect("run aiperf cache");
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert_eq!(output.status.code(), Some(1), "{args:?}: {output:?}");
        assert!(
            !stderr.contains(secret) && !stdout.contains(secret),
            "{args:?}: {output:?}"
        );
    }
}

/// `aiperf profile` statically validates each resolved run in the parent,
/// inside the load's secret scope, so an env-substituted credential never
/// reaches the `--execute-v2` child's diagnostics. The echoing vehicle is a
/// *value* the loader substitutes — the prompt `isl` distribution — whose
/// rejected decode names the substituted string, so the parent refuses the
/// run before any child is spawned.
///
/// The vehicle is deliberately a value, not a mapping key: the pinned oracle
/// substitutes values only — `{k: substitute_env_vars(v, ...)}` passes `k`
/// through unchanged (`ai-dynamo/aiperf @ 62510dc2b`) — so a reference in a key is
/// never resolved and cannot carry a credential into a diagnostic.
#[test]
fn profile_static_validation_scrubs_environment_credentials() {
    let secret = "db-password-secret-profile-3";
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {prompts: {isl: \"${DB_PASSWORD}\", osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (dir, path) = write_config("profile-secret.yaml", source);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--config"])
    .arg(&path)
    .arg("--output-artifact-dir")
    .arg(dir.path().join("artifacts"))
    .env("DB_PASSWORD", secret)
    .output()
    .expect("run aiperf profile");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert_ne!(output.status.code(), Some(0), "{output:?}");
    assert!(
        !stderr.contains(secret) && !stdout.contains(secret),
        "{output:?}"
    );
    assert!(stderr.contains("<redacted>"), "{stderr}");
    assert!(
        stderr.contains("invalid distribution"),
        "the parent must reject statically: {stderr}"
    );
    assert!(
        !stdout.contains("AIPerf run started"),
        "no execution child may spawn: {stdout}"
    );
}

/// Phase-model constraints run before parent config validators even when an
/// earlier phase is valid and the later phase also duplicates its name.
#[test]
fn user_centric_constraint_precedes_cross_phase_duplicate_in_native_cli() {
    let dir = tempfile::tempdir().expect("create temp dir");
    for (index, (name, sessions, expected, status)) in [
        (
            "Profiling",
            3,
            "Phase 'Profiling': --num-sessions (3) must be >= --num-users (4). Each user needs at least one session.",
            1,
        ),
        ("Profiling", 4, "duplicate phase name 'Profiling'", 1),
        ("load", 4, "Configuration valid:", 0),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {{prompts: {{isl: 8, osl: 4}}, turns: {{mean: 3}}}}\n  phases:\n    - {{name: profiling, kind: profiling, type: concurrency, requests: 1, concurrency: 1}}\n    - {{name: {name}, kind: profiling, type: user_centric, rate: 2, users: 4, sessions: {sessions}, requests: 8}}\n"
        );
        let path = dir.path().join(format!("precedence-{index}.yaml"));
        std::fs::write(&path, source).expect("write config");
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(status), "{output:?}");
        let diagnostic = if status == 0 {
            String::from_utf8_lossy(&output.stdout)
        } else {
            String::from_utf8_lossy(&output.stderr)
        };
        assert!(diagnostic.contains(expected), "{index}: {diagnostic}");
    }
}

#[test]
fn fixed_rate_authoring_rejects_configured_rate_at_validation() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let trace = dir.path().join("schedule.jsonl");
    std::fs::write(
        &trace,
        "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20,\"output_length\":2}\n",
    )
    .expect("write trace");
    let path = dir.path().join("fixed-rate.yaml");
    std::fs::write(
        &path,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  dataset: {{type: file, path: {}, format: mooncake_trace}}\n  phases: {{type: fixed_schedule, requests: 1, rate: 5}}\n",
            trace.display(),
        ),
    )
    .expect("write config");
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("rate"));
}

#[test]
fn uc_authoring_rejects_configured_smoothness_at_validation() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let path = dir.path().join("user-centric-smoothness.yaml");
    std::fs::write(
        &path,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: m\n",
            "  endpoint: {type: chat, url: http://127.0.0.1:8000}\n",
            "  dataset: {prompts: {isl: 8, osl: 4}, turns: {mean: 3}}\n",
            "  phases: {type: user_centric, rate: 5, users: 2, requests: 10, smoothness: 2}\n",
        ),
    )
    .expect("write config");
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("smoothness"));
}

/// Python `UserCentricPhase` validators reject rate-series and insufficient
/// budgets at config load. Native matches the oracle's acceptance of prefill
/// admission on user-centric phases while keeping the budget and rate-series
/// refusals.
#[test]
fn user_centric_constraints_are_rejected_at_validation_time() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let series = dir.path().join("series.json");
    std::fs::write(
        &series,
        r#"[{"time_s": 0, "qps": 1}, {"time_s": 5, "qps": 2}]"#,
    )
    .expect("write series");
    let series = series.to_string_lossy();
    let cases = [
        (
            format!("requests: 20\n    rate_series: {series}\n"),
            "user-centric phases do not support rate_series".to_owned(),
        ),
        (
            format!("rate: 2\n    requests: 20\n    rate_series: {series}\n"),
            "rate and rate_series are mutually exclusive".to_owned(),
        ),
        (
            "rate: 2\n    sessions: 3\n    requests: 3\n".to_owned(),
            "Phase 'profiling': --num-sessions (3) must be >= --num-users (4). \
             Each user needs at least one session."
                .to_owned(),
        ),
        (
            "rate: 2\n    requests: 3\n".to_owned(),
            "Phase 'profiling': --request-count (3) must be >= --num-users (4). \
             Each user needs at least one request."
                .to_owned(),
        ),
        // Orphan ramps remain refused; targeted ramps are supported.
        (
            "rate: 2\n    requests: 20\n    prefill_ramp: {duration: 5.0, strategy: linear}\n"
                .to_owned(),
            "user-centric prefill_ramp requires prefill_concurrency".to_owned(),
        ),
    ];
    for (index, (phase_fields, expected)) in cases.iter().enumerate() {
        let body = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}, turns: {{mean: 3}}}}\n\
\x20 phases:\n\
\x20   type: user_centric\n\
\x20   users: 4\n\
\x20   {phase_fields}"
        );
        let path = dir.path().join(format!("uc-{index}.yaml"));
        std::fs::write(&path, body).expect("write config");
        let out = validate(&path);
        assert_eq!(out.status.code(), Some(1), "{index}: {out:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(expected.as_str()), "{index}: {stderr}");
    }
}

/// The pinned oracle accepts `prefill_concurrency` on a user-centric phase and
/// enforces it per turn through `CreditIssuer`; native matches that acceptance
/// because the user-centric scheduler owns a prefill admission pool. The
/// streaming requirement (`validate_prefill_requires_streaming`) still
/// applies.
#[test]
fn user_centric_prefill_concurrency_is_accepted_at_validation_time() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let accepted = dir.path().join("uc-prefill.yaml");
    std::fs::write(
        &accepted,
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: m\n\
         \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
         \x20 dataset: {prompts: {isl: 8, osl: 4}, turns: {mean: 3}}\n\
         \x20 phases:\n\
         \x20   type: user_centric\n\
         \x20   users: 4\n\
         \x20   rate: 2\n\
         \x20   requests: 20\n\
         \x20   prefill_concurrency: 2\n",
    )
    .expect("write config");
    let out = validate(&accepted);
    assert_eq!(out.status.code(), Some(0), "{out:?}");

    let ramped = dir.path().join("uc-prefill-ramp.yaml");
    let mut body = std::fs::read_to_string(&accepted).expect("read accepted config");
    body.push_str("    prefill_ramp: {duration: 5.0, strategy: linear}\n");
    std::fs::write(&ramped, body).expect("write ramped config");
    let out = validate(&ramped);
    assert_eq!(out.status.code(), Some(0), "{out:?}");

    let non_streaming = dir.path().join("uc-prefill-no-stream.yaml");
    std::fs::write(
        &non_streaming,
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
         \x20 model: m\n\
         \x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: false}\n\
         \x20 dataset: {prompts: {isl: 8, osl: 4}, turns: {mean: 3}}\n\
         \x20 phases:\n\
         \x20   type: user_centric\n\
         \x20   users: 4\n\
         \x20   rate: 2\n\
         \x20   requests: 20\n\
         \x20   prefill_concurrency: 2\n",
    )
    .expect("write config");
    let out = validate(&non_streaming);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("prefill_concurrency requires endpoint.streaming=true"),
        "{stderr}"
    );
}

/// The flat phase item authoring must REFUSE fields that do not apply to the
/// authored phase type — the oracle's strict models reject them with
/// `extra_forbidden` (extra="forbid"), and native must not silently discard
/// them during variant construction. Five representative cells plus the
/// family they generalize; valid controls accept.
#[test]
fn config_validate_refuses_inapplicable_flat_phase_fields() {
    let dir = tempfile::tempdir().expect("create phase fixtures");
    let cases: Vec<(&str, &str, &str)> = vec![
        // (phase_type, inapplicable field line, expected refusal fragment)
        (
            "constant",
            "smoothness: 0.5",
            "smoothness is not supported on constant phases",
        ),
        (
            "poisson",
            "smoothness: 0.5",
            "smoothness is not supported on poisson phases",
        ),
        (
            "concurrency",
            "rate: 5",
            "rate is not supported on concurrency phases",
        ),
        (
            "poisson",
            "users: 2",
            "users is not supported on poisson phases",
        ),
        (
            "poisson",
            "startOffset: 1",
            "startOffset is not supported on poisson phases",
        ),
        (
            "constant",
            "endOffset: 9",
            "endOffset is not supported on constant phases",
        ),
        (
            "gamma",
            "users: 2",
            "users is not supported on gamma phases",
        ),
        (
            "user_centric",
            "endOffset: 9",
            "endOffset is not supported on user_centric phases",
        ),
        (
            "fixed_schedule",
            "users: 2",
            "users is not supported on fixed_schedule phases",
        ),
        (
            "fixed_schedule",
            "smoothness: 0.5",
            "smoothness is not supported on fixed_schedule phases",
        ),
        (
            "concurrency",
            "autoOffset: false",
            "autoOffset is not supported on concurrency phases",
        ),
    ];
    for (index, (phase_type, field, expected)) in cases.iter().enumerate() {
        let rate_line = match *phase_type {
            "poisson" | "gamma" | "constant" => "    rate: 10\n",
            "user_centric" => "    rate: 10\n    users: 4\n",
            _ => "",
        };
        let body = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {{prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases:\n\
\x20   type: {phase_type}\n\
{rate_line}\
\x20   requests: 3\n\
\x20   {field}\n"
        );
        let path = dir.path().join(format!("inapplicable-{index}.yaml"));
        std::fs::write(&path, body).expect("write config");
        let out = validate(&path);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{index} ({phase_type} + {field}): {out:?}"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(expected),
            "{index} ({phase_type} + {field}): {stderr}"
        );
    }

    // Controls: the applicable forms of the same fields accept.
    let accepts: Vec<(&str, &str)> = vec![
        ("constant", "    rate: 10\n    requests: 3\n"),
        (
            "gamma",
            "    rate: 10\n    smoothness: 0.5\n    requests: 3\n",
        ),
        (
            "user_centric",
            "    rate: 10\n    users: 4\n    requests: 4\n",
        ),
        (
            "fixed_schedule",
            "    autoOffset: false\n    startOffset: 1\n    requests: 3\n",
        ),
    ];
    for (index, (phase_type, fields)) in accepts.iter().enumerate() {
        // fixed_schedule is trace-authoritative: the control needs a
        // timestamped trace dataset to clear the timing-data check.
        let dataset_line = if *phase_type == "fixed_schedule" {
            let trace = dir.path().join("trace.jsonl");
            std::fs::write(
                &trace,
                "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20,\"output_length\":2}\n",
            )
            .expect("write trace");
            format!(
                "{{type: file, path: {}, format: mooncake_trace}}",
                trace.display()
            )
        } else {
            "{prompts: {isl: 8, osl: 4}}".to_owned()
        };
        let body = format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n\
\x20 dataset: {dataset_line}\n\
\x20 phases:\n\
\x20   type: {phase_type}\n\
{fields}"
        );
        let path = dir.path().join(format!("applicable-{index}.yaml"));
        std::fs::write(&path, body).expect("write config");
        let out = validate(&path);
        assert_eq!(
            out.status.code(),
            Some(0),
            "control {index} ({phase_type}): {out:?}"
        );
    }
}

/// A typo'd key inside `phases:` names the key, the YAML path, and the file,
/// rather than an untagged-enum fallback that would swallow all three.
#[test]
fn typoed_phase_key_names_key_path_and_file() {
    let (_dir, path) = write_config(
        "typo.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases:\n\
\x20   - type: concurrency\n\
\x20     concurrancy: 1\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
    assert!(
        stderr.contains(&path.display().to_string()),
        "the file must be named: {stderr}"
    );
    assert!(
        stderr.contains("unknown field `concurrancy`"),
        "the typo'd key must be named: {stderr}"
    );
    assert!(
        stderr.contains("phases"),
        "the YAML path must be named: {stderr}"
    );
    assert!(
        !stderr.contains("untagged enum OneOrMany"),
        "the untagged fallback must be gone: {stderr}"
    );
}

/// A YAML syntax error names the file and the 1-based line/column
/// where the document broke.
#[test]
fn yaml_syntax_error_names_file_line_and_column() {
    let (_dir, path) = write_config("syntax.yaml", "benchmark: [unclosed\n");
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
    assert!(
        stderr.contains(&path.display().to_string()),
        "the file must be named: {stderr}"
    );
    assert!(
        stderr.contains("at line") && stderr.contains("column"),
        "the break position must be named: {stderr}"
    );
}

/// A missing config file names the path; an empty one names the
/// path with the document-shape error.
#[test]
fn missing_and_empty_config_name_the_path() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let missing = dir.path().join("missing.yaml");
    let out = validate(&missing);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
    assert!(
        stderr.contains(&missing.display().to_string()),
        "the missing path must be named: {stderr}"
    );

    let (_dir2, empty) = write_config("empty.yaml", "");
    let out = validate(&empty);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
    assert!(
        stderr.contains(&empty.display().to_string()),
        "the empty file's path must be named: {stderr}"
    );
}

/// The flat authoring shape (body keys at the top level, no `benchmark:`
/// envelope) names every misplaced key and the required envelope rather than
/// a bare "missing field" error that would not explain the shape is
/// unsupported. The oracle auto-migrates
/// this shape in place with a deprecation warning (oracle
/// `_auto_migrate_flat_shape`); native
/// rejects it with migration instructions.
#[test]
fn flat_shape_names_misplaced_keys_and_the_envelope_fix() {
    let (_dir, path) = write_config(
        "flat.yaml",
        "model: org/model\n\
endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
phases: {type: concurrency, requests: 1, concurrency: 1}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("config invalid"), "{stderr}");
    assert!(
        stderr.contains(&path.display().to_string()),
        "the file must be named: {stderr}"
    );
    assert!(
        stderr.contains(
            "Config-v2 requires a benchmark envelope: top-level keys [endpoint, model, phases] \
             belong under `benchmark:` (schemaVersion defaults to \"2.0\"); Python aiperf \
             auto-nests these keys with a deprecation warning, but native AIPerf requires \
             explicit nesting; see docs/tutorials/yaml-config.md"
        ),
        "the flat-shape migration hint must be verbatim: {stderr}"
    );
    assert!(
        !stderr.contains("missing field"),
        "the flat shape must not degrade to the bare envelope error: {stderr}"
    );
}

/// rateSeries point-level decode errors name the field through the real
/// `config validate` binary, rather than collapsing every one to an untagged
/// enum's "data did not match any variant".
#[test]
fn config_validate_rate_series_point_errors_name_the_field() {
    // Unknown point member.
    let (_dir, path) = write_config(
        "bad-point.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases:\n\
\x20 - type: poisson\n\
\x20   rate: 2\n\
\x20   rateSeries: {points: [{timeS: 0, qps: 10, bogus: 1}, {timeS: 5, qps: 20}]}\n",
    );
    let out = validate(&path);
    assert_eq!(out.status.code(), Some(1), "{out:?}");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("bogus"), "must name the member: {stderr}");
    assert!(
        stderr.contains("unknown field"),
        "must keep the refusal kind: {stderr}"
    );

    // Bad scalar type names the field path. The fixture name carries no
    // field spelling, so the assertion binds the error text, not the
    // echoed path (with the path named `bad-qps.yaml` this
    // assertion was vacuous — `config validate` echoes the file path).
    let (_dir2, path2) = write_config(
        "type-error.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
\x20 phases:\n\
\x20 - type: poisson\n\
\x20   rate: 2\n\
\x20   rateSeries: [{timeS: 0, qps: \"ten\"}, {timeS: 5, qps: 20}]\n",
    );
    let out2 = validate(&path2);
    assert_eq!(out2.status.code(), Some(1), "{out2:?}");
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("qps: invalid type"),
        "must bind the field path to the type detail: {stderr2}"
    );
    assert!(
        stderr2.contains("expected f64"),
        "must keep the type detail: {stderr2}"
    );
}

/// The oracle hoists dataset-level `isl`/`osl` into `prompts` for synthetic
/// datasets (`_hoist_synthetic_prompt_fields` and
/// `SyntheticDataset._hoist_isl_osl_shortcuts`; both pinned revisions and
/// upstream main). The helm CRD preserves the shorthand keys under the
/// union-typed `dataset` node, so the materializer must accept them: the
/// shorthand alone creates the section, and an authored `prompts` member
/// wins over the shorthand.
#[test]
fn config_v2_synthetic_dataset_level_isl_osl_hoist_into_prompts() {
    // Shorthand only: creates the prompts section.
    let (_dir, path) = write_config(
        "dataset-shorthand.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {type: synthetic, isl: 8, osl: 4}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    );
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("expanded JSON document");
    let prompts = &expanded["variations"][0]["benchmark"]["datasets"][0]["prompts"];
    assert_eq!(
        prompts["isl"]["value"],
        serde_json::json!(8.0),
        "dataset-level isl hoists into prompts.isl: {prompts}"
    );
    assert_eq!(
        prompts["osl"]["value"],
        serde_json::json!(4.0),
        "dataset-level osl hoists into prompts.osl: {prompts}"
    );

    // Authored prompts members win over the shorthand.
    let (_dir2, path2) = write_config(
        "dataset-shorthand-precedence.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {type: synthetic, isl: 8, osl: 4, prompts: {isl: 16}}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    );
    let out2 = expand(&path2);
    assert_eq!(out2.status.code(), Some(0), "{out2:?}");
    let expanded2: serde_json::Value =
        serde_json::from_slice(&out2.stdout).expect("expanded JSON document");
    let prompts2 = &expanded2["variations"][0]["benchmark"]["datasets"][0]["prompts"];
    assert_eq!(
        prompts2["isl"]["value"],
        serde_json::json!(16.0),
        "an authored prompts.isl wins over the shorthand: {prompts2}"
    );
    assert_eq!(
        prompts2["osl"]["value"],
        serde_json::json!(4.0),
        "the osl shorthand still hoists: {prompts2}"
    );

    // File datasets have no `isl` shorthand (the oracle's FileDataset is
    // extra="forbid" without it). The authored path must exist so the
    // shorthand refusal, not a load failure, is the observed error.
    let dir3 = tempfile::tempdir().expect("create temp dir");
    let traces = dir3.path().join("traces.jsonl");
    std::fs::write(&traces, b"{\"text\": \"hello\"}\n").expect("write trace fixture");
    let path3 = dir3.path().join("file-dataset-isl.yaml");
    std::fs::write(
        &path3,
        format!(
            "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: m\n\
\x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n\
\x20 dataset: {{type: file, path: {}, isl: 8}}\n\
\x20 phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
            traces.to_string_lossy()
        ),
    )
    .expect("write config");
    let out3 = validate(&path3);
    assert_eq!(out3.status.code(), Some(1), "{out3:?}");
    assert!(
        String::from_utf8_lossy(&out3.stderr).contains("dataset-level isl"),
        "must name the refused shorthand: {out3:?}"
    );
}

/// The oracle's `ModelItem` (in both pinned revisions
/// and upstream main) declares per-model `lora`/`modalities`/`tokenizer`;
/// the CRD's union-typed `models` node preserves them, so an admitted CR
/// must decode. The wire `ModelItem` carries the members (declarative on
/// both engines — no selection strategy consumes them).
#[test]
fn config_v2_models_items_carry_lora_modalities_tokenizer() {
    let source = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 models:\n\
\x20   strategy: weighted\n\
\x20   items:\n\
\x20   - name: base-model\n\
\x20     weight: 1.0\n\
\x20     lora: adapter-7\n\
\x20     modalities: [text, image]\n\
\x20     tokenizer: {name: hf/other-tokenizer}\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n";
    let (_dir, path) = write_config("models-items.yaml", source);
    let out = expand(&path);
    assert_eq!(out.status.code(), Some(0), "{out:?}");
    let expanded: serde_json::Value =
        serde_json::from_slice(&out.stdout).expect("expanded JSON document");
    let item = &expanded["variations"][0]["benchmark"]["models"]["items"][0];
    assert_eq!(item["name"], serde_json::json!("base-model"));
    assert_eq!(item["weight"], serde_json::json!(1.0));
    assert_eq!(
        item["lora"],
        serde_json::json!("adapter-7"),
        "the per-model lora member carries through: {item}"
    );
    assert_eq!(
        item["modalities"],
        serde_json::json!(["text", "image"]),
        "the per-model modalities member carries through: {item}"
    );
    assert_eq!(
        item["tokenizer"]["name"],
        serde_json::json!("hf/other-tokenizer"),
        "the per-model tokenizer override carries through: {item}"
    );

    // Weighted selection validates the total; it does not normalize it.
    let (_invalid_dir, invalid_path) = write_config(
        "models-items-invalid-weight.yaml",
        &source.replace("weight: 1.0", "weight: 0.5"),
    );
    let invalid = validate(&invalid_path);
    assert_eq!(invalid.status.code(), Some(1), "{invalid:?}");
    assert!(invalid.stdout.is_empty(), "{invalid:?}");
    assert!(
        String::from_utf8_lossy(&invalid.stderr).contains("model weights must sum to 1.0"),
        "{invalid:?}"
    );

    // Unknown members still fail closed.
    let (_dir2, path2) = write_config(
        "models-items-unknown.yaml",
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 models:\n\
\x20   items: [{name: m, bogus: 1}]\n\
\x20 endpoint: {type: chat, url: \"http://127.0.0.1:8000\"}\n\
\x20 dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    );
    let out2 = validate(&path2);
    assert_eq!(out2.status.code(), Some(1), "{out2:?}");
    // The models union is untagged: the refusal names the section, not the
    // unknown member (serde untagged variants discard member detail).
    assert!(
        String::from_utf8_lossy(&out2.stderr).contains("benchmark.models"),
        "must refuse at the models section: {out2:?}"
    );
}

/// An explicitly typed path-backed graph source is not opened by static validation.
fn graph_contract_document(format: &str, phases: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "schemaVersion": "2.0",
        "benchmark": {
            "model": "m", "tokenizer": {"name": "builtin"},
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000", "streaming": true},
            "dataset": {"type": "file", "format": format, "path": "/not-opened/graph.jsonl"},
            "phases": phases
        }
    })
}

/// Every authored graph refusal must reach the public command, not just a
/// private helper. Valid controls also guard against an unrelated earlier error.
#[test]
fn config_v2_graph_execution_contract_public_refusal_rows() {
    use serde_json::json;

    let profiling =
        json!({"name": "profiling", "type": "concurrency", "concurrency": 4, "requests": 1});
    // Each row must clear every validator that runs before
    // `validate_graph_execution_contract`; a shape an earlier rule refuses
    // would prove that rule, not the graph one this test names.
    for (name, format, phases, expected) in [
        (
            "user-centric",
            "agent_recording",
            // `validate_user_centric_constraints` runs first and requires one
            // request per user, so `requests` must be >= `users`.
            json!([{"name": "profiling", "type": "user_centric", "rate": 1, "users": 4, "requests": 4}]),
            "graph phase 0 must use concurrency, poisson, gamma, constant, source_paced, or fixed_schedule scheduling",
        ),
        (
            "fixed-filter",
            "tracelab",
            json!([{"name": "profiling", "type": "fixed_schedule", "start_offset": 1, "auto_offset": false, "requests": 1}]),
            "graph phase 0 fixed_schedule start_offset/end_offset trace filtering is not supported on the graph arm",
        ),
        (
            "fixed-ramp",
            "tracelab",
            json!([{"name": "profiling", "type": "fixed_schedule", "requests": 1, "rate_ramp": {"duration": 1, "strategy": "linear"}}]),
            "graph phase 0 fixed_schedule phases own their arrival timing and do not accept ramps",
        ),
        (
            "rate-target",
            "agent_recording",
            json!([{"name": "profiling", "type": "concurrency", "concurrency": 4, "requests": 1, "rate_ramp": {"duration": 1, "strategy": "linear"}}]),
            "graph phase 0 rate_ramp requires a rate-controlled phase",
        ),
        (
            "concurrency-target",
            "agent_recording",
            json!([{"name": "profiling", "type": "constant", "rate": 10, "requests": 1, "concurrency_ramp": {"duration": 1, "strategy": "linear"}}]),
            "graph phase 0 concurrency_ramp requires a concurrency target",
        ),
        (
            "prefill-target",
            "agent_recording",
            json!([{"name": "profiling", "type": "constant", "rate": 10, "requests": 1, "prefill_ramp": {"duration": 1, "strategy": "linear"}}]),
            "graph phase 0 prefill_ramp requires prefill_concurrency",
        ),
        (
            "dag-jsonl-warmup-fixed-format",
            "dag_jsonl",
            json!([{"name": "warmup", "type": "fixed_schedule", "requests": 1}, profiling.clone()]),
            "graph warmup fixed_schedule cannot replay a dag_jsonl recorded timeline; only a \
             profiling fixed_schedule phase replays its timestamps, so author the warmup as a \
             concurrency or rate phase (phase 0)",
        ),
        (
            "warmup-fixed-format",
            "agent_recording",
            json!([{"name": "warmup", "type": "fixed_schedule", "requests": 1}, profiling.clone()]),
            "graph fixed_schedule requires a format whose recorded starts are absolute (weka_trace, tracelab, or a timestamped dag_jsonl); \"agent_recording\" cannot honor a recorded timeline",
        ),
    ] {
        let document = graph_contract_document(format, phases);
        let (dir, path) = write_config(name, &serde_yaml::to_string(&document).unwrap());
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(1), "{name}: {output:?}");
        assert!(output.stdout.is_empty(), "{name}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected), "{name}: {stderr}");
        let control = graph_contract_document(format, json!([profiling.clone()]));
        std::fs::write(&path, serde_yaml::to_string(&control).unwrap()).unwrap();
        let accepted = validate(&path);
        assert_eq!(accepted.status.code(), Some(0), "{name}: {accepted:?}");
        assert!(String::from_utf8_lossy(&accepted.stdout).contains("Configuration valid:"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }
    // A timestamped `dag_jsonl` replays a recorded fixed schedule, so
    // admission must not refuse the format. The plan-time timing probe reads
    // the file's first turn, so the row points at the real timestamped fixture.
    let mut document = graph_contract_document(
        "dag_jsonl",
        json!([{"name": "profiling", "type": "fixed_schedule", "requests": 1}]),
    );
    document["benchmark"]["dataset"]["path"] = json!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/fixed_schedule.dag.jsonl"
    ));
    let (dir, path) = write_config(
        "dag-jsonl-fixed-format",
        &serde_yaml::to_string(&document).unwrap(),
    );
    let accepted = validate(&path);
    assert_eq!(accepted.status.code(), Some(0), "{accepted:?}");
    assert!(
        String::from_utf8_lossy(&accepted.stdout).contains("Configuration valid:"),
        "{accepted:?}"
    );
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    // Negative control on the same document: a timestamp-free DAG corpus has
    // no recorded instant to replay, so static admission refuses it with the
    // dag_jsonl first-record message (which names `timestamp`, not `delay`).
    document["benchmark"]["dataset"]["path"] = json!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/small.dag.jsonl"
    ));
    let (_untimed_dir, untimed) = write_config(
        "dag-jsonl-untimed-fixed",
        &serde_yaml::to_string(&document).unwrap(),
    );
    let refused = validate(&untimed);
    assert_eq!(refused.status.code(), Some(1), "{refused:?}");
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(
        stderr.contains(
            "add a `timestamp` to the first turn of every root conversation (a `delay` is not \
             replayed)"
        ),
        "{stderr}"
    );
    let mut document = graph_contract_document("agent_recording", json!([profiling]));
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("model");
    document["benchmark"]["models"] = json!({"strategy": "random", "items": [{"name": "m"}]});
    let (_dir, path) = write_config("model-strategy", &serde_yaml::to_string(&document).unwrap());
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("authored graph runs require round_robin model selection")
    );
    document["benchmark"]["models"]["strategy"] = json!("round_robin");
    std::fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
    let accepted = validate(&path);
    assert_eq!(accepted.status.code(), Some(0), "{accepted:?}");
}

#[test]
fn config_v2_dag_fixed_schedule_worker_group_topology() {
    use serde_json::json;

    let fixture_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/fixed_schedule.dag.jsonl"
    );
    let fixture = std::fs::read_to_string(fixture_path).unwrap();
    let inline_records = fixture
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .collect::<Vec<_>>();
    let mut base = graph_contract_document(
        "dag_jsonl",
        json!([{"name": "profiling", "type": "fixed_schedule", "sessions": 2}]),
    );
    base["benchmark"]["dataset"]["path"] = json!(fixture_path);
    for (source, worker_groups, expected_code) in [
        ("explicit", 1, 0),
        ("explicit", 2, 1),
        ("detected", 1, 0),
        ("detected", 2, 1),
        ("inline", 1, 0),
        ("inline", 2, 1),
    ] {
        let mut document = base.clone();
        if source != "explicit" {
            document["benchmark"]["dataset"]
                .as_object_mut()
                .unwrap()
                .remove("format");
        }
        if source == "inline" {
            document["benchmark"]["dataset"] = json!({
                "type": "file", "records": inline_records.clone()
            });
        }
        document["benchmark"]["runtime"] = if source == "explicit" && worker_groups == 2 {
            // Keep one default-dispatch topology refusal; other accepted rows
            // select the documented autonomous graph-replay mode.
            json!({"worker_groups": worker_groups})
        } else {
            json!({"worker_groups": worker_groups, "dispatch": "independent"})
        };
        let (dir, path) = write_config(
            &format!("dag-{source}-worker-groups-{worker_groups}"),
            &serde_yaml::to_string(&document).unwrap(),
        );
        let result = validate_from_config_dir(&path);
        assert_eq!(result.status.code(), Some(expected_code), "{result:?}");
        if expected_code == 0 {
            assert!(String::from_utf8_lossy(&result.stdout).contains("Configuration valid:"));
        } else {
            assert!(result.stdout.is_empty(), "{result:?}");
            assert!(
                String::from_utf8_lossy(&result.stderr)
                    .contains("dag_jsonl fixed_schedule is unsupported with worker_groups > 1"),
                "{result:?}"
            );
        }
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            1,
            "{source}/{worker_groups}: validation created an artifact or sibling file"
        );
    }

    let check_row =
        |name: &str, document: serde_json::Value, expected_code: i32, diagnostics: &[&str]| {
            let (dir, path) = write_config(name, &serde_yaml::to_string(&document).unwrap());
            let result = validate_from_config_dir(&path);
            assert_eq!(
                result.status.code(),
                Some(expected_code),
                "{name}: {result:?}"
            );
            if expected_code == 0 {
                assert!(
                    String::from_utf8_lossy(&result.stdout).contains("Configuration valid:"),
                    "{name}: {result:?}"
                );
            } else {
                assert!(result.stdout.is_empty(), "{name}: {result:?}");
            }
            let stderr = String::from_utf8_lossy(&result.stderr);
            for diagnostic in diagnostics {
                assert!(
                    stderr.contains(diagnostic),
                    "{name}: missing {diagnostic:?}: {result:?}"
                );
            }
            assert_eq!(
                std::fs::read_dir(dir.path()).unwrap().count(),
                1,
                "{name}: validation created an artifact or sibling file"
            );
        };
    let inline_document = |records: serde_json::Value, runtime: Option<serde_json::Value>| {
        let mut document = base.clone();
        document["benchmark"]["dataset"] = json!({"type": "file", "records": records});
        if let Some(runtime) = runtime {
            document["benchmark"]["runtime"] = runtime;
        } else {
            document["benchmark"]
                .as_object_mut()
                .unwrap()
                .remove("runtime");
        }
        document
    };

    // Default topology and local threads never become a distributed DAG refusal.
    check_row(
        "dag-inline-default-runtime",
        inline_document(json!(inline_records.clone()), None),
        0,
        &[],
    );
    check_row(
        "dag-inline-local-multiworker",
        inline_document(
            json!(inline_records.clone()),
            Some(json!({"worker_groups": 1, "workers": 4, "dispatch": "independent"})),
        ),
        0,
        &[],
    );

    // Only the fixed-schedule phase is restricted; ordinary distributed DAG runs remain valid.
    let mut ordinary = graph_contract_document(
        "dag_jsonl",
        json!([{"name": "profiling", "type": "concurrency", "concurrency": 1, "sessions": 2}]),
    );
    ordinary["benchmark"]["dataset"] = json!({"type": "file", "records": inline_records.clone()});
    ordinary["benchmark"]["runtime"] = json!({"worker_groups": 2});
    check_row("dag-inline-ordinary-two-groups", ordinary, 0, &[]);

    // A combined generic+graph overlap fails before topology admission and names both formats and remedies.
    let ambiguous = json!([{
        "session_id":"s", "turns":[{"messages":[]}], "round_index":0,
        "input_tokens_total":1, "prefix_tokens":0, "newly_append_tokens":1,
        "timing_events":[]
    }]);
    check_row(
        "dag-tracelab-inline-ambiguous",
        inline_document(ambiguous, Some(json!({"worker_groups": 1}))),
        1,
        &[
            "multiple dataset loaders recognize",
            "dag_jsonl",
            "tracelab",
            "--custom-dataset-type",
            "format:",
        ],
    );

    // Warmup refusal precedes the multi-group topology refusal even when both apply.
    let mut warmup = base.clone();
    warmup["benchmark"]["phases"] = json!([
        {
            "name": "warmup", "type": "fixed_schedule",
            "exclude_from_results": true, "requests": 1
        },
        {"name": "profiling", "type": "concurrency", "concurrency": 1, "requests": 1}
    ]);
    warmup["benchmark"]["runtime"] = json!({"worker_groups": 2});
    check_row(
        "dag-warmup-fixed-schedule-two-groups",
        warmup,
        1,
        &["graph warmup fixed_schedule cannot replay a dag_jsonl recorded timeline"],
    );

    // Request-free orchestrators use their timestamped children at both source boundaries.
    let request_free = json!([
        {"session_id":"root", "orchestrator":true, "rounds":1, "spawns":["left"]},
        {"session_id":"left", "turns":[{"messages":[], "timestamp":0, "max_tokens":1}]}
    ]);
    let request_free_dir = tempfile::tempdir().unwrap();
    let request_free_path = request_free_dir.path().join("request-free.dag.jsonl");
    std::fs::write(
        &request_free_path,
        format!("{}\n{}\n", request_free[0], request_free[1]),
    )
    .unwrap();
    for inline in [false, true] {
        for worker_groups in [1, 2] {
            let mut document = base.clone();
            document["benchmark"]["dataset"] = if inline {
                json!({"type": "file", "records": request_free.clone()})
            } else {
                json!({"type": "file", "path": request_free_path.display().to_string()})
            };
            document["benchmark"]["runtime"] =
                json!({"worker_groups": worker_groups, "dispatch": "independent"});
            let expected_code = if worker_groups == 1 { 0 } else { 1 };
            let diagnostics: &[&str] = if worker_groups == 1 {
                &[]
            } else {
                &["dag_jsonl fixed_schedule is unsupported with worker_groups > 1"]
            };
            check_row(
                &format!("request-free-inline-{inline}-groups-{worker_groups}"),
                document,
                expected_code,
                diagnostics,
            );
        }
    }

    // Path-backed neighboring formats keep distributed fixed schedules. Their
    // omitted inline forms are covered at the resolver unit boundary; public
    // fixed-schedule validation correctly requires timing fields on inline rows.
    let neighbor_dir = tempfile::tempdir().unwrap();
    for (format, filename, records) in [
        (
            "weka_trace",
            "trace.json",
            json!({
                "id":"s", "models":[], "block_size":64,
                "hash_id_scope":"local", "requests":[]
            }),
        ),
        (
            "tracelab",
            "trace.jsonl",
            json!({
                "session_id":"s", "round_index":0, "input_tokens_total":1,
                "prefix_tokens":0, "newly_append_tokens":1, "timing_events":[]
            }),
        ),
    ] {
        let path = neighbor_dir.path().join(filename);
        std::fs::write(&path, format!("{records}\n")).unwrap();
        let mut document = base.clone();
        document["benchmark"]["dataset"] = json!({"type": "file", "path": path});
        document["benchmark"]["runtime"] = json!({"worker_groups": 2, "dispatch": "independent"});
        check_row(&format!("{format}-path-two-groups"), document, 0, &[]);

        let mut default_dispatch = base.clone();
        default_dispatch["benchmark"]["dataset"] = json!({"type": "file", "path": path});
        default_dispatch["benchmark"]["runtime"] = json!({"worker_groups": 2});
        check_row(
            &format!("{format}-path-default-dispatch-two-groups"),
            default_dispatch,
            1,
            &["recorded graph fixed_schedule requires runtime.dispatch = independent"],
        );
    }
}

#[test]
fn config_v2_graph_handoff_accepts_incoming_seamless_and_drain() {
    use serde_json::json;

    for cache_pressure in [false, true] {
        let mut warmup = json!({"name": "priming", "kind": "warmup", "exclude_from_results": true, "type": "concurrency", "concurrency": 4});
        if cache_pressure {
            warmup["requests"] = json!(1);
            warmup["agentic_cache_warmup_duration"] = json!(1);
        }
        let mut document = graph_contract_document(
            "agent_recording",
            json!([
                warmup,
                {"name": "profiling", "type": "concurrency", "concurrency": 4, "requests": 1, "seamless": true}
            ]),
        );
        if cache_pressure {
            // `validate_agentic_cache_warmup` runs first and refuses the
            // duration on a run with no reconstruction consumer, so select the
            // graph arm the handoff rule below actually guards.
            document["benchmark"]["replay_engine"] = json!("graph");
        }
        let (_dir, path) = write_config("handoff", &serde_yaml::to_string(&document).unwrap());
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        document["benchmark"]["phases"][1]["seamless"] = json!(false);
        std::fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
        let accepted = validate(&path);
        assert_eq!(accepted.status.code(), Some(0), "{accepted:?}");
    }
}

#[test]
fn config_v2_graph_playback_scope_and_resume_precedence() {
    use serde_json::json;

    let mut document = graph_contract_document(
        "agent_recording",
        json!([
            {"name": "profiling", "type": "concurrency", "concurrency": 4, "requests": 1}
        ]),
    );
    document["benchmark"]["dataset"]["graph"] = json!({"playback_output": "/not-written/playback"});
    document["benchmark"]["runtime"] = json!({"worker_groups": 2});
    let (dir, path) = write_config("playback", &serde_yaml::to_string(&document).unwrap());
    let output = validate(&path);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr).contains(
            "dataset.graph.playback_output is incompatible with runtime.worker_groups > 1"
        )
    );

    document["benchmark"]["runtime"]["worker_groups"] = json!(1);
    std::fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
    let single_group = validate(&path);
    assert_eq!(single_group.status.code(), Some(0), "{single_group:?}");
    document["benchmark"]["runtime"]["worker_groups"] = json!(2);
    document["benchmark"]["accuracy"] = json!({"benchmark": "mmlu"});
    std::fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
    let accuracy = validate(&path);
    assert_eq!(accuracy.status.code(), Some(0), "{accuracy:?}");
    document["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("accuracy");
    document["benchmark"]["dataset"]["graph"]["resume"] = json!(true);
    std::fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
    let both = validate(&path);
    assert_eq!(both.status.code(), Some(1), "{both:?}");
    assert!(both.stdout.is_empty(), "{both:?}");
    let stderr = String::from_utf8_lossy(&both.stderr);
    assert!(
        stderr.contains("dataset.graph.resume is incompatible with runtime.worker_groups > 1"),
        "{stderr}"
    );
    assert!(!stderr.contains("playback_output"), "{stderr}");
    document["benchmark"]["dataset"]["graph"]
        .as_object_mut()
        .unwrap()
        .remove("playback_output");
    std::fs::write(&path, serde_yaml::to_string(&document).unwrap()).unwrap();
    let resume_only = validate(&path);
    assert_eq!(resume_only.status.code(), Some(1), "{resume_only:?}");
    assert_eq!(resume_only.stderr, both.stderr);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
}

/// The `generated_agent` run-shape refusals, reached through the public
/// `aiperf config validate` command.
///
/// `validate_generated_agent` (the core crate's validate module) is unit-tested
/// against a decoded `BenchmarkConfig`; these prove the wiring end to end —
/// that a Config-v2 document authoring `format: generated_agent` resolves to a
/// config whose dataset token and phase kinds actually reach the refusal, and
/// that the refusal surfaces on stderr with a nonzero exit.
mod generated_agent_run_shape {
    use super::{validate, write_config};

    /// A minimal, otherwise-valid `generated_agent` run. `phases` and
    /// `runtime` are the two members each case varies; `runtime` is the whole
    /// `runtime:` line, or empty for the default single worker group.
    fn config(phases: &str, runtime: &str) -> String {
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n\
             \x20 dataset: {{type: file, format: generated_agent, path: /tmp/profile.toml, sampling: sequential}}\n\
             \x20 phases: {phases}\n\
             {runtime}"
        )
    }

    /// The refusal message for a config that must fail, or a panic naming the
    /// run that unexpectedly passed.
    fn refusal(name: &str, body: &str) -> String {
        let (_dir, path) = write_config(name, body);
        let output = validate(&path);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{name} must be refused: {output:?}"
        );
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    /// The control: the shape every refusal below is a deviation from. A
    /// `source_paced` profiling phase with no stop is the profile's own finite
    /// plan (`validate_phase_stops`), and the profile path is never opened at
    /// validation time.
    #[test]
    fn config_v2_generated_agent_accepts_a_source_paced_phase() {
        let (_dir, path) = write_config(
            "generated-agent-ok.yaml",
            &config("{name: profiling, type: source_paced}", ""),
        );
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
    }

    /// A `centralized` dispatch selector is refused across worker groups: the
    /// controller's issuer cannot reconstruct the source's pacing.
    #[test]
    fn config_v2_generated_agent_refuses_centralized_dispatch_across_worker_groups() {
        let stderr = refusal(
            "generated-agent-centralized.yaml",
            &config(
                "{name: profiling, type: source_paced}",
                "  runtime: {worker_groups: 2, dispatch: centralized}\n",
            ),
        );
        assert!(stderr.contains("dispatch: centralized"), "{stderr}");
        assert!(stderr.contains("2 worker groups"), "{stderr}");
    }

    /// A phase `sessions` or `requests` bound is refused across worker groups
    /// too: the controller would slice it by tree residue, while a streams
    /// profile partitions by stream slot and an arrivals profile by planned
    /// arrival.
    #[test]
    fn config_v2_generated_agent_refuses_a_phase_bound_across_worker_groups() {
        for (name, phase) in [
            (
                "generated-agent-sessions-bound.yaml",
                "{name: profiling, type: source_paced, sessions: 4}",
            ),
            (
                "generated-agent-requests-bound.yaml",
                "{name: profiling, type: source_paced, requests: 4}",
            ),
        ] {
            let stderr = refusal(name, &config(phase, "  runtime: {worker_groups: 2}\n"));
            assert!(
                stderr.contains("refuses a sessions or requests bound"),
                "{name}: {stderr}"
            );
            assert!(stderr.contains("stream slot"), "{name}: {stderr}");
            assert!(stderr.contains("planned arrival"), "{name}: {stderr}");
        }
    }

    /// A Config v2 document cannot carry a generated_agent option key on
    /// another format. The document grammar refuses an authored `options` map
    /// on a file dataset outright, but a public dataset with an explicit
    /// source keeps its authored `options` bag, which no CLI flag guards; on a
    /// format with no plan `plan_fidelity_gate` would pass (or fail) without
    /// judging a planned request. Every key the adapter reads is refused,
    /// naming the format and the key.
    #[test]
    fn config_v2_refuses_generated_agent_option_keys_on_another_format() {
        for key in [
            "harness_headers",
            "dynamo_session_final",
            "arrival_rate_scale",
            "plan_fidelity_gate",
            "salt",
            "execution_nonce",
        ] {
            let stderr = refusal(
                &format!("public-{key}.yaml"),
                &format!(
                    "schemaVersion: \"2.0\"\n\
                     benchmark:\n\
                     \x20 model: mock-model\n\
                     \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:8000\"}}\n\
                     \x20 dataset:\n\
                     \x20   type: public\n\
                     \x20   name: someorg/some-dataset\n\
                     \x20   format: hf_conversation\n\
                     \x20   source: {{type: hugging_face, dataset: someorg/some-dataset}}\n\
                     \x20   options: {{{key}: true}}\n\
                     \x20 phases: [{{name: profiling, type: concurrency, requests: 1, concurrency: 1}}]\n"
                ),
            );
            assert!(
                stderr.contains(&format!("dataset.options.{key}")),
                "{key}: {stderr}"
            );
            assert!(stderr.contains("\"hf_conversation\""), "{key}: {stderr}");
            assert!(
                stderr.contains("read only by a generated_agent dataset"),
                "{key}: {stderr}"
            );
        }
    }

    /// The same bound is accepted on one worker group: there is no controller
    /// lane to slice it, and the phase is still the source's own plan.
    #[test]
    fn config_v2_generated_agent_accepts_a_phase_bound_on_one_worker_group() {
        let (_dir, path) = write_config(
            "generated-agent-one-group-bound.yaml",
            &config(
                "{name: profiling, type: source_paced, sessions: 4}",
                "  runtime: {worker_groups: 1}\n",
            ),
        );
        let output = validate(&path);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
    }

    /// Every phase must be `source_paced`: the profile's load section sets the
    /// pace, so an authored request rate or concurrency kind is refused — on
    /// the profiling phase and on the warmup phase alike.
    #[test]
    fn config_v2_generated_agent_refuses_a_non_source_paced_phase() {
        let stderr = refusal(
            "generated-agent-concurrency-phase.yaml",
            &config(
                "{name: profiling, type: concurrency, concurrency: 8, requests: 10}",
                "",
            ),
        );
        assert!(stderr.contains("must be source_paced"), "{stderr}");
        assert!(stderr.contains("--request-rate"), "{stderr}");

        let stderr = refusal(
            "generated-agent-warmup-concurrency-phase.yaml",
            &config(
                "{name: warmup, type: concurrency, concurrency: 2, exclude_from_results: true, requests: 10}",
                "",
            ),
        );
        assert!(stderr.contains("must be source_paced"), "{stderr}");
        assert!(stderr.contains("--warmup-concurrency"), "{stderr}");
    }

    /// The cache-pressure recycle replays trees with immediate arrivals, so it
    /// cannot preserve the profile's stream or arrival pacing.
    #[test]
    fn config_v2_generated_agent_refuses_the_cache_pressure_warmup() {
        let stderr = refusal(
            "generated-agent-cache-warmup.yaml",
            &config(
                "[{name: warmup, type: source_paced, exclude_from_results: true, agentic_cache_warmup_duration: 30.0}, \
                 {name: profiling, type: source_paced}]",
                "",
            ),
        );
        assert!(stderr.contains("agentic_cache_warmup_duration"), "{stderr}");
        assert!(stderr.contains("stream or arrival pacing"), "{stderr}");
    }

    /// `benchmark.burst_phase_starts` would collapse every planned tree's
    /// arrival offset to zero. The CLI flag is refused at CLI admission; the
    /// Config-v2 key reaches only this run-shape check.
    #[test]
    fn config_v2_generated_agent_refuses_burst_phase_starts() {
        let body = config("{name: profiling, type: source_paced}", "")
            .replace("  phases:", "  burst_phase_starts: true\n  phases:");
        let stderr = refusal("generated-agent-burst.yaml", &body);
        assert!(stderr.contains("burst_phase_starts"), "{stderr}");
        assert!(stderr.contains("arrival schedule"), "{stderr}");
    }

    /// The refusals are keyed on the dataset format token, so an otherwise
    /// identical run authoring a different graph format keeps its own rules.
    #[test]
    fn config_v2_generated_agent_refusals_leave_other_formats_alone() {
        let body = config("{name: profiling, type: source_paced}", "")
            .replace("format: generated_agent", "format: agent_recording");
        let (_dir, path) = write_config("agent-recording-source-paced.yaml", &body);
        let output = validate(&path);
        // `agent_recording` is not a source-paced graph format, so the
        // `source_paced` phase itself is what is refused here — not the
        // generated_agent run shape.
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(stderr.contains("source-paced graph dataset"), "{stderr}");
        // The `source_paced` refusal names `generated_agent` in parentheses,
        // as the format that would make the phase legal, so the bare token
        // proves nothing. Every run-shape refusal instead takes the format as
        // the subject of its sentence (`generated_agent phase …`,
        // `generated_agent across …`); those are the messages that must be
        // absent here.
        assert!(!stderr.contains("generated_agent phase"), "{stderr}");
        assert!(!stderr.contains("generated_agent across"), "{stderr}");
    }
}

/// `--agent-salt` overlays a Config-v2 `generated_agent` file dataset (whose
/// own grammar refuses an `options:` block) with the adapter's salt grammar,
/// refuses a malformed value before the run starts, and refuses any other
/// dataset format rather than carrying a salt it would ignore.
#[test]
fn agent_salt_is_validated_and_refused_off_generated_agent() {
    let dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        dir.path().join("agent.toml"),
        "schema_version = 5\nseed = 42\n[load]\nnum_sessions = 1\nconcurrent_sessions = 1\n",
    )
    .expect("write generated_agent profile");
    std::fs::write(
        dir.path().join("trace.jsonl"),
        "{\"timestamp\":0,\"input_length\":8,\"output_length\":4,\"hash_ids\":[1]}\n",
    )
    .expect("write mooncake trace");
    let config = |format: &str, file: &str| {
        let path = dir.path().join(format!("{format}.yaml"));
        std::fs::write(
            &path,
            format!(
                "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {{type: chat, url: http://127.0.0.1:8000, streaming: true}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: file, format: {format}, path: {file}}}\n  phases: [{{name: profiling, type: source_paced}}]\nruntime:\n  ui: none\n"
            ),
        )
        .expect("write config");
        path
    };
    let agent = config("generated_agent", "agent.toml");
    let profile = |path: &Path, salt: &str| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "profile",
            "--config",
            path.to_str().unwrap(),
            "--agent-salt",
            salt,
            "--show-env",
        ])
        .current_dir(dir.path())
        .output()
        .expect("run aiperf profile")
    };

    for salt in ["run", "none", "fixed:12345", "fixed:18446744073709551615"] {
        let output = profile(&agent, salt);
        assert!(output.status.success(), "{salt}: {output:?}");
    }
    for (salt, fragment) in [
        (
            "fixed:+12345",
            "must be fixed:<u64> with ASCII decimal digits",
        ),
        ("fixed:", "must be fixed:<u64> with ASCII decimal digits"),
        ("fixed: 1", "must be fixed:<u64> with ASCII decimal digits"),
        ("fixed:18446744073709551616", "does not fit in a u64"),
        ("random", "must be `run`, `none` or `fixed:<u64>`"),
    ] {
        let output = profile(&agent, salt);
        assert!(!output.status.success(), "{salt}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(fragment),
            "{salt}: {output:?}"
        );
    }

    // The source_paced phase belongs to generated_agent; a mooncake trace
    // uses an ordinary request-count phase.
    let trace = dir.path().join("mooncake.yaml");
    std::fs::write(
        &trace,
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  tokenizer: {name: builtin}\n  dataset: {type: file, format: mooncake_trace, path: trace.jsonl}\n  phases: [{name: profiling, type: concurrency, concurrency: 1, requests: 1}]\nruntime:\n  ui: none\n",
    )
    .expect("write mooncake config");
    let output = profile(&trace, "fixed:1");
    assert!(!output.status.success(), "{output:?}");
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--agent-salt applies only to a generated_agent dataset"),
        "{output:?}"
    );
}

/// Every generated_agent dataset-option flag, `--agent-execution-nonce`
/// included, overlays a Config-v2 `generated_agent` dataset and is refused for
/// any other format rather than carried silently and ignored. A malformed
/// nonce is refused before the run starts with the adapter's own parse.
#[test]
fn generated_agent_option_flags_are_refused_off_generated_agent() {
    let dir = tempfile::tempdir().expect("create temp dir");
    std::fs::write(
        dir.path().join("agent.toml"),
        "schema_version = 5\nseed = 42\n[load]\nnum_sessions = 1\nconcurrent_sessions = 1\n",
    )
    .expect("write generated_agent profile");
    std::fs::write(
        dir.path().join("trace.jsonl"),
        "{\"timestamp\":0,\"input_length\":8,\"output_length\":4,\"hash_ids\":[1]}\n",
    )
    .expect("write mooncake trace");
    let agent = dir.path().join("agent.yaml");
    std::fs::write(
        &agent,
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  tokenizer: {name: builtin}\n  dataset: {type: file, format: generated_agent, path: agent.toml}\n  phases: [{name: profiling, type: source_paced}]\nruntime:\n  ui: none\n",
    )
    .expect("write generated_agent config");
    let trace = dir.path().join("mooncake.yaml");
    std::fs::write(
        &trace,
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  tokenizer: {name: builtin}\n  dataset: {type: file, format: mooncake_trace, path: trace.jsonl}\n  phases: [{name: profiling, type: concurrency, concurrency: 1, requests: 1}]\nruntime:\n  ui: none\n",
    )
    .expect("write mooncake config");
    let profile = |path: &Path, flag: &[&str]| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["profile", "--config", path.to_str().unwrap()])
        .args(flag)
        .arg("--show-env")
        .current_dir(dir.path())
        .output()
        .expect("run aiperf profile")
    };

    const NONCE: &str = "01234567-89ab-4def-8edc-ba9876543210";
    let flags: [(&str, &[&str]); 6] = [
        (
            "--agent-harness-headers",
            &["--agent-harness-headers", "claude-code"],
        ),
        ("--dynamo-session-final", &["--dynamo-session-final"]),
        (
            "--agent-arrival-rate-scale",
            &["--agent-arrival-rate-scale", "2"],
        ),
        ("--plan-fidelity-gate", &["--plan-fidelity-gate"]),
        ("--agent-salt", &["--agent-salt", "fixed:1"]),
        (
            "--agent-execution-nonce",
            &["--agent-execution-nonce", NONCE],
        ),
    ];
    for (flag, args) in flags {
        let output = profile(&trace, args);
        assert!(!output.status.success(), "{flag}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains(&format!("{flag} applies only to a generated_agent dataset")),
            "{flag}: {output:?}"
        );
    }

    let output = profile(&agent, &["--agent-execution-nonce", NONCE]);
    assert!(output.status.success(), "{output:?}");
    for invalid in ["not-a-uuid", "01234567-89ab-4def-8edc-ba987654321"] {
        let output = profile(&agent, &["--agent-execution-nonce", invalid]);
        assert!(!output.status.success(), "{invalid}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("--agent-execution-nonce") && stderr.contains("is not a UUID"),
            "{invalid}: {output:?}"
        );
    }
}

/// A config file that cannot be read must name *why* on both authoring
/// surfaces. `config validate` routes the read failure through `print_invalid`,
/// which prints the full cause chain; `config expand` must do the same rather than
/// print only the outer `inspect Config-v2 file …` context and drop the io
/// cause, which would tell a user who mistyped a path (or hit EACCES, or a
/// non-UTF-8 file) which file failed but not the reason. The two commands must
/// agree.
#[test]
fn an_unreadable_config_file_names_its_cause_from_validate_and_expand() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let missing = dir.path().join("does-not-exist.yaml");
    let run = |command: &str| {
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", command, &missing.to_string_lossy()])
        .output()
        .expect("run native config command")
    };
    for command in ["validate", "expand"] {
        let output = run(command);
        assert_eq!(output.status.code(), Some(1), "{command}: {output:?}");
        assert!(output.stdout.is_empty(), "{command}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("config invalid"), "{command}: {stderr}");
        assert!(
            stderr.contains("caused by:"),
            "{command} dropped the read failure's cause chain: {stderr}"
        );
        assert!(
            stderr.contains("os error 2"),
            "{command} did not name the io cause: {stderr}"
        );
    }
}

/// A preview must never accept a materialized variation execution refuses.
///
/// `profile` validates a resolved run in its parent with
/// `profile::validate_run_in_parent` — the engine's static admission plus the
/// direct-wire framing contract — and `config validate` applies the same pair
/// to every sweep coordinate. `config expand` must apply both halves too;
/// with only the wire half it would print variations that both other surfaces
/// refuse for every admission rule that lives in static validation and not in
/// materialization. An
/// unregistered accuracy benchmark is admitted by materialization
/// (`benchmark.accuracy.benchmark` is a plain string in the typed model) and
/// refused by `validate_accuracy_selection`, so it is the discriminating
/// input: `config validate` exits 1, and a wire-only `config expand` would
/// exit 0 and print the variation list.
#[test]
fn expand_refuses_a_variation_static_admission_refuses() {
    let base = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";

    // Every shape the preview can take: the single variation of a plain
    // document, a grid coordinate that inherits the base's defect, and a
    // scenario coordinate that carries it alone.
    let documents = [
        (
            "plain_unknown_benchmark",
            format!("{base}  accuracy: {{benchmark: not-a-real-benchmark}}\n"),
            "not-a-real-benchmark",
        ),
        (
            "plain_unknown_grader",
            format!("{base}  accuracy: {{benchmark: gsm8k, grader: not-a-grader}}\n"),
            "not-a-grader",
        ),
        (
            "grid_unknown_benchmark",
            "schemaVersion: \"2.0\"\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [2, 4]\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  accuracy: {benchmark: not-a-real-benchmark}\n".to_owned(),
            "not-a-real-benchmark",
        ),
        (
            "scenario_unknown_benchmark",
            format!(
                "{base}sweep:\n  type: scenarios\n  runs:\n    - name: clean\n    - name: bad\n      benchmark:\n        accuracy: {{benchmark: not-a-real-benchmark}}\n"
            ),
            "not-a-real-benchmark",
        ),
    ];

    for (name, body, offending) in &documents {
        let (_dir, path) = write_config(&format!("{name}.yaml"), body);

        let validated = validate(&path);
        assert_eq!(
            validated.status.code(),
            Some(1),
            "{name}: config validate must refuse the document: {validated:?}"
        );

        let expanded = expand(&path);
        assert_eq!(
            expanded.status.code(),
            Some(1),
            "{name}: config expand must refuse a variation static admission refuses: {expanded:?}"
        );
        let stderr = String::from_utf8_lossy(&expanded.stderr);
        assert!(
            stderr.contains("config invalid"),
            "{name}: the refusal must use the config-invalid envelope: {stderr}"
        );
        assert!(
            stderr.contains(offending),
            "{name}: the refusal must name the offending id: {stderr}"
        );
        assert!(stderr.contains("validate variation"), "{name}: {stderr}");
        assert!(
            stderr.contains(&path.display().to_string()),
            "{name}: {stderr}"
        );
        if *name == "scenario_unknown_benchmark" {
            assert!(stderr.contains("validate variation 1 (bad)"), "{stderr}");
        }
        assert!(
            expanded.stdout.is_empty(),
            "{name}: a refused document must emit no preview payload: {expanded:?}"
        );
    }

    // Controls: a registered accuracy selection and a sweep without one still
    // preview, so the admission adds no refusal to a document that runs.
    for (name, body) in [
        (
            "plain_registered_accuracy",
            format!("{base}  accuracy: {{benchmark: mmlu}}\n"),
        ),
        (
            "grid_registered_accuracy",
            "schemaVersion: \"2.0\"\nsweep:\n  type: grid\n  parameters:\n    phases.profiling.concurrency: [2, 4]\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  accuracy: {benchmark: mmlu}\n".to_owned(),
        ),
        ("plain_without_accuracy", base.to_owned()),
    ] {
        let (_dir, path) = write_config(&format!("{name}.yaml"), &body);
        let validated = validate(&path);
        assert_eq!(
            validated.status.code(),
            Some(0),
            "{name}: the control must still validate: {validated:?}"
        );
        let expanded = expand(&path);
        assert_eq!(
            expanded.status.code(),
            Some(0),
            "{name}: the control must still expand: {expanded:?}"
        );
        let payload: serde_json::Value =
            serde_json::from_slice(&expanded.stdout).expect("expand emits a JSON payload");
        assert!(
            payload["variations"]
                .as_array()
                .is_some_and(|v| !v.is_empty()),
            "{name}: the control must emit variations: {payload}"
        );
    }
}

#[test]
fn expand_admits_all_coordinates_before_index_selection_and_show_env() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\nsweep:\n  type: scenarios\n  runs:\n    - name: clean\n    - name: bad\n      benchmark:\n        accuracy: {benchmark: not-a-real-benchmark}\n";
    let (_dir, path) = write_config("late-bad-coordinate.yaml", source);
    for format in ["text", "json", "yaml"] {
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args([
            "config",
            "expand",
            path.to_str().unwrap(),
            "--format",
            format,
            "--index",
            "0",
            "--show-env",
        ])
        .output()
        .expect("run config expand");
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("validate variation 1 (bad)"), "{stderr}");
        assert!(stderr.contains(&path.display().to_string()), "{stderr}");
        assert!(stderr.contains("not-a-real-benchmark"), "{stderr}");
        assert!(
            !stderr.contains("# Config-v2 environment overlay fields"),
            "{stderr}"
        );
    }
}

#[test]
fn expand_preserves_coordinate_only_admission_when_all_coordinates_replace_a_bad_base() {
    let source = "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: \"http://127.0.0.1:8000\", streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n  accuracy: {benchmark: not-a-real-benchmark}\nsweep:\n  type: scenarios\n  runs:\n    - name: repaired\n      benchmark:\n        accuracy: {benchmark: mmlu}\n";
    let (_dir, path) = write_config("overridden-bad-base.yaml", source);
    let validated = validate(&path);
    assert_eq!(validated.status.code(), Some(1), "{validated:?}");
    assert!(String::from_utf8_lossy(&validated.stderr).contains("not-a-real-benchmark"));
    let expanded = expand(&path);
    assert!(expanded.status.success(), "{expanded:?}");
    let payload: serde_json::Value = serde_json::from_slice(&expanded.stdout).unwrap();
    let variations = payload["variations"].as_array().unwrap();
    assert_eq!(variations.len(), 1);
    assert_eq!(variations[0]["label"], "repaired");
    assert_eq!(variations[0]["benchmark"]["accuracy"]["benchmark"], "mmlu");
}

/// Authoring media domains apply to disabled and enabled tracks alike.
/// Enabled negative cases also cross the profile CLI admission boundary; the
/// accepted controls below prove validation, not successful encoder execution.
/// The oracle's field constraints are at content.py:672-685 and video.py:44-112
/// at a56e9873. Generator checks are enablement-gated, so these are not a
/// promise that every disabled-track document fails execution.
#[test]
fn synthetic_media_channel_bounds_are_refused_at_validation() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset:\n    type: synthetic\n    prompts: {isl: 8, osl: 4}\n{MEDIA}  phases: {type: concurrency, requests: 1, concurrency: 1}\n";

    let cases = [
        (
            "    video: {audio: {channels: 5}}\n",
            "dataset.video.audio.channels must be 0, 1, or 2",
        ),
        (
            "    video: {audio: {channels: 0, codec: aac}}\n",
            "dataset.video.audio.codec is set while dataset.video.audio.channels is 0",
        ),
        (
            "    video: {audio: {channels: 1, depth: 12}}\n",
            "dataset.video.audio.depth must be 8, 16, 24, or 32",
        ),
        (
            "    video: {audio: {channels: 0, depth: 12}}\n",
            "dataset.video.audio.depth must be 8, 16, 24, or 32",
        ),
        (
            "    audio: {channels: 5}\n",
            "dataset.audio.channels must be 1 or 2",
        ),
        (
            "    audio: {batchSize: 1, channels: 5}\n",
            "dataset.audio.channels must be 1 or 2",
        ),
        (
            "    audio: {batchSize: 1, channels: 0}\n",
            "dataset.audio.channels must be 1 or 2",
        ),
        (
            "    video: {width: 16, height: 16, audio: {channels: 5}}\n",
            "dataset.video.audio.channels must be 0, 1, or 2",
        ),
        (
            "    video: {width: 16, height: 16, audio: {channels: 0, codec: aac}}\n",
            "dataset.video.audio.codec is set while dataset.video.audio.channels is 0",
        ),
        (
            "    video: {width: 16, height: 16, audio: {channels: 1, depth: 12}}\n",
            "dataset.video.audio.depth must be 8, 16, 24, or 32",
        ),
    ];
    for (media, expected) in cases {
        let (dir, path) = write_config("media-bounds.yaml", &base.replace("{MEDIA}", media));
        let output = validate(&path);
        assert!(!output.status.success(), "accepted {media}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "wrong diagnostic for {media}: {output:?}"
        );
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["profile", "--config"])
        .arg(&path)
        .args(["--dry-run", "--artifact-dir"])
        .arg(dir.path().join("artifacts"))
        .output()
        .expect("run profile media admission");
        assert_eq!(output.status.code(), Some(1), "{media}: {output:?}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains(expected),
            "profile must refuse the same media domain: {media}: {output:?}"
        );
    }

    // The in-domain siblings stay accepted: the refusal is the bound, not the
    // subtable.
    for media in [
        "    video: {audio: {channels: 2}}\n",
        "    video: {audio: {channels: 0}}\n",
        "    video: {audio: {channels: 1, depth: 24}}\n",
        "    audio: {channels: 2}\n",
        "    audio: {batchSize: 1, channels: 1}\n",
        "    audio: {batchSize: 1, channels: 2}\n",
        "    video: {width: 16, height: 16, audio: {channels: 0, depth: 16}}\n",
        "    video: {width: 16, height: 16, audio: {channels: 2, depth: 24}}\n",
    ] {
        let (_dir, path) = write_config("media-in-domain.yaml", &base.replace("{MEDIA}", media));
        let output = validate(&path);
        assert!(output.status.success(), "refused {media}: {output:?}");
    }
}

/// `aiperf config validate` rejects an unrecognized `AIPERF_DATASET_HF_ROUTE`
/// value, so a typo cannot silently keep the default route through a long
/// acquisition. Runs the real binary with the variable set, which is the
/// operator-facing surface the pure resolver test cannot cover.
#[test]
fn config_validate_rejects_an_unrecognized_hf_route() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    let (_dir, path) = write_config("hf-route.yaml", base);
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate", &path.to_string_lossy()])
    .env("AIPERF_DATASET_HF_ROUTE", "artifactt")
    .output()
    .expect("run aiperf config validate");
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AIPERF_DATASET_HF_ROUTE"),
        "the failure must name the variable: {stderr}"
    );
    assert!(
        stderr.contains("viewer, artifact, auto"),
        "the failure must name the accepted spellings: {stderr}"
    );
}

/// An unknown transport selector is refused by the supported-transport rule
/// in object and string form, in any case, before the artifact directory is
/// created.
#[test]
fn unknown_transport_is_refused_before_execution() {
    for (field, selection) in [
        (
            "benchmark.transport.type",
            "  endpoint: {type: chat, url: http://127.0.0.1:9}\n  transport: {type: not_a_transport}\n",
        ),
        (
            "benchmark.transport",
            "  endpoint: {type: chat, url: http://127.0.0.1:9}\n  transport: not_a_transport\n",
        ),
        (
            "benchmark.endpoint.transport",
            "  endpoint: {type: chat, url: http://127.0.0.1:9, transport: not_a_transport}\n",
        ),
    ] {
        for spelling in ["not_a_transport", "NOT_A_TRANSPORT", "Not_A_Transport"] {
            let selection = selection.replace("not_a_transport", spelling);
            let source = format!(
                "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n{selection}  tokenizer: {{name: builtin}}\n  dataset: {{type: synthetic, prompts: {{isl: 8, osl: 4}}}}\n  phases: {{type: concurrency, requests: 1, concurrency: 1}}\n"
            );
            let (dir, path) = write_config("unknown-transport.yaml", &source);
            let artifacts = dir.path().join("must-not-exist");
            let profile = Command::new(crate::native_executable::binary(env!(
                "CARGO_BIN_EXE_aiperf"
            )))
            .args([
                "profile",
                "--config",
                path.to_str().unwrap(),
                "--artifact-dir",
                artifacts.to_str().unwrap(),
                "--ui",
                "none",
            ])
            .output()
            .expect("run profile with an unknown transport");
            assert_eq!(profile.status.code(), Some(1), "{field}: {profile:?}");
            assert!(
                !artifacts.exists(),
                "a refused input must not start execution"
            );
        }
    }
}

/// Run `config validate` with a scrubbed colour environment plus `extra_env`,
/// so an ambient `NO_COLOR`/`CLICOLOR*` in CI cannot flip the expectation.
fn validate_with_color_env(path: &Path, extra_env: &[(&str, &str)]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["config", "validate", &path.to_string_lossy()])
        .env_remove("NO_COLOR")
        .env_remove("CLICOLOR_FORCE")
        .env_remove("CLICOLOR")
        .env_remove("TERM");
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command.output().expect("run aiperf config validate")
}

/// The composed environment-to-output path of the diagnostic colour policy:
/// `CLICOLOR_FORCE` alone restores ANSI on a piped stderr, and `NO_COLOR`
/// outranks it when both are exported. The unit tests pin `should_use_color`
/// itself; this pins the `stderr_color_enabled()` wrapper and the
/// `config validate` consumer that reads it, so a transposed or dropped
/// argument in the wrapper cannot pass the suite.
#[test]
fn no_color_outranks_clicolor_force_in_config_validate_diagnostics() {
    let source = "schemaVersion: '2.0'\nbenchmark:\n  model: m\n  endpoint: {type: chat, url: http://127.0.0.1:8000, streaming: true}\n  dataset: {type: synthetic, prompts: {isl: 8, osl: 4}}\n  phases: {name: profiling, type: concurrency, concurrency: 4, requests: 2, prefillConcurrency: 8}\n";
    let (_dir, path) = write_config("color-precedence.yaml", source);

    let forced = validate_with_color_env(&path, &[("CLICOLOR_FORCE", "1")]);
    assert_eq!(forced.status.code(), Some(1), "{forced:?}");
    let forced_stderr = String::from_utf8_lossy(&forced.stderr);
    assert!(
        forced_stderr.contains("aiperf: config invalid"),
        "{forced_stderr}"
    );
    assert!(
        forced.stderr.windows(2).any(|window| window == b"\x1b["),
        "CLICOLOR_FORCE must colour the diagnostic on a pipe:\n{forced_stderr}"
    );

    let suppressed = validate_with_color_env(&path, &[("CLICOLOR_FORCE", "1"), ("NO_COLOR", "1")]);
    assert_eq!(suppressed.status.code(), Some(1), "{suppressed:?}");
    let suppressed_stderr = String::from_utf8_lossy(&suppressed.stderr);
    assert!(
        suppressed_stderr.contains("aiperf: config invalid"),
        "{suppressed_stderr}"
    );
    assert!(
        !suppressed
            .stderr
            .windows(2)
            .any(|window| window == b"\x1b["),
        "NO_COLOR must outrank CLICOLOR_FORCE for the same consumer:\n{suppressed_stderr}"
    );
}

/// Shared phase validation precedes scenario locks: a kindless case-variant
/// `Profiling` phase must not run as measured profiling without the scenario's
/// timing or locks. The refusal names the phase and migration choices;
/// explicit kinds or exclusion from results still admit the same name.
#[test]
fn scenario_refuses_an_unrecognised_kindless_profiling_phase() {
    let dir = tempfile::tempdir().expect("create temp dir");
    let trace = dir.path().join("agentic.dag.jsonl");
    std::fs::write(
        &trace,
        "{\"session_id\":\"root\",\"context_mode\":\"deltas_with_responses\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"u0\"}],\"max_tokens\":4,\"timestamp\":0}]}\n",
    )
    .expect("write trace");
    for (index, (kind, status, expected)) in [
        (
            "",
            1,
            &[
                "Phase 'Profiling': kind is required for non-canonical phase names",
                "set kind to 'profiling' (measured) or 'warmup'",
                "exclude_from_results: true to run it as warmup",
            ][..],
        ),
        ("kind: profiling, ", 0, &["Configuration valid:"][..]),
        ("kind: warmup, ", 0, &["Configuration valid:"][..]),
        (
            "exclude_from_results: true, ",
            0,
            &["Configuration valid:"][..],
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let path = dir.path().join(format!("scenario-phase-role-{index}.yaml"));
        std::fs::write(
            &path,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: m\n  scenario: agentperf-v2\n  endpoint: {{type: chat, url: \"http://127.0.0.1:8000\", streaming: true}}\n  dataset: {{type: file, path: {}, format: dag_jsonl}}\n  phases:\n    - {{name: main, kind: profiling, type: concurrency, concurrency: 1, requests: 1}}\n    - {{name: Profiling, {kind}type: concurrency, concurrency: 1, requests: 1}}\n",
                trace.display(),
            ),
        )
        .expect("write config");
        let output = validate(&path);
        let diagnostic = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.status.code(), Some(status), "{index}: {diagnostic}");
        for expected in expected {
            assert!(diagnostic.contains(expected), "{index}: {diagnostic}");
        }
    }
}
