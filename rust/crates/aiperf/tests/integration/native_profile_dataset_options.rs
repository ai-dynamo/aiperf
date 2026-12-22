// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset/media/replay flags must survive the native CLI-to-runtime boundary.

use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::process::{Command, Output};
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

fn run_profile(artifact_dir: &Path, extra: &[&str]) -> Output {
    run_profile_with_concurrency(artifact_dir, true, extra)
}

/// Auto-promotion cases run without the helper's otherwise-default
/// `--concurrency`, which a fixed-schedule replay would carry as a session cap.
fn run_profile_without_concurrency(artifact_dir: &Path, extra: &[&str]) -> Output {
    run_profile_with_concurrency(artifact_dir, false, extra)
}

fn run_profile_with_concurrency(artifact_dir: &Path, concurrency: bool, extra: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command.args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--dry-run",
        "--dry-run-clock",
        "sim",
    ]);
    if concurrency {
        command.args(["--concurrency", "1"]);
    }
    command.args([
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ]);
    if !extra.contains(&"--request-count") {
        command.args(["--request-count", "2"]);
    }
    command.args(extra).output().expect("spawn native profile")
}

fn resolved_input(artifact_dir: &Path) -> Value {
    fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(Result::ok)
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .find_map(|document| document.get("input_config").cloned())
        .expect("find resolved input_config summary")
}

/// A `profile --config` run whose model, endpoint, and phases come from the
/// document, so no CLI flag competes with an authored field. The CLI still
/// supplies the tokenizer and the dry-run clock the shared helper uses.
fn run_config_profile(config_path: &Path, artifact_dir: &Path, extra: &[&str]) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["profile", "--config"])
        .arg(config_path)
        .args([
            "--tokenizer",
            "builtin",
            "--dry-run",
            "--dry-run-clock",
            "sim",
            "--output-artifact-dir",
        ])
        .arg(artifact_dir)
        .args(extra);
    command.output().expect("spawn native profile")
}

#[test]
fn authored_file_wrap_intent_survives_cli_and_yaml_lowering() {
    let scratch = tempfile::tempdir().unwrap();
    for format in ["single_turn", "multi_turn", "random_pool"] {
        let path = scratch.path().join(format!("{format}.jsonl"));
        let row = if format == "multi_turn" {
            json!({"turns":[{"text":"wrap policy","output_length":1}]})
        } else if format == "single_turn" {
            json!({"text":"wrap policy","output_length":1})
        } else {
            json!({"text":"wrap policy"})
        };
        fs::write(&path, format!("{row}\n")).unwrap();
        let config = scratch.path().join(format!("{format}.yaml"));
        for wrap in [false, true] {
            fs::write(
                &config,
                format!(
                    "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {{type: chat, url: http://127.0.0.1:9}}\n  dataset:\n    type: file\n    path: {}\n    format: {format}\n    entries: 1\n    synthesis: {{allow_dataset_wrap: {wrap}}}\n  phases: {{type: concurrency, requests: 2, concurrency: 1}}\n",
                    path.display()
                ),
            )
            .unwrap();
            for yaml in [false, true] {
                let artifacts = tempfile::tempdir().unwrap();
                let output = if yaml {
                    run_config_profile(&config, artifacts.path(), &[])
                } else {
                    run_profile(
                        artifacts.path(),
                        &[
                            "--input-file",
                            path.to_str().unwrap(),
                            "--custom-dataset-type",
                            format,
                            "--num-dataset-entries",
                            "1",
                            if wrap {
                                "--allow-dataset-wrap"
                            } else {
                                "--no-allow-dataset-wrap"
                            },
                        ],
                    )
                };
                let stdout = String::from_utf8_lossy(&output.stdout);
                let stderr = String::from_utf8_lossy(&output.stderr);
                let diagnostic = format!("stdout:\n{stdout}\nstderr:\n{stderr}");
                assert_eq!(
                    output.status.success(),
                    wrap,
                    "{format}, yaml={yaml}: {diagnostic}"
                );
                if wrap {
                    let resolved = resolved_input(artifacts.path());
                    assert_eq!(
                        resolved["datasets"][0]["synthesis"]["allow_dataset_wrap"],
                        true
                    );
                } else {
                    assert!(
                        diagnostic.contains("--no-allow-dataset-wrap")
                            && diagnostic.contains(format)
                            && diagnostic.contains("may be reused"),
                        "{diagnostic}"
                    );
                    assert!(!artifacts.path().join("aiperf-v2.json").exists());
                }
            }
        }
        // A CLI override must replace an authored false rather than being
        // silently ignored when --config selects the file dataset.
        let text = fs::read_to_string(&config)
            .unwrap()
            .replace("allow_dataset_wrap: true", "allow_dataset_wrap: false");
        fs::write(&config, text).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_config_profile(&config, artifacts.path(), &["--allow-dataset-wrap"]);
        assert!(
            output.status.success(),
            "{format}: stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            resolved_input(artifacts.path())["datasets"][0]["synthesis"]["allow_dataset_wrap"],
            true
        );
    }
}

/// Pin the public flag boundary on CLI-only, config-authored, and config
/// replacement journeys. No file/public/HF source may silently discard seq-dist:
/// every journey must fail without writing an artifact.
#[test]
fn sequence_distribution_refuses_non_synthetic_sources_on_every_cli_journey() {
    let scratch = tempfile::tempdir().unwrap();
    let trace = scratch.path().join("trace.jsonl");
    fs::write(&trace, "{\"text\":\"hello\",\"output_length\":4}\n").unwrap();
    let trace_path = trace.to_str().unwrap();
    let config = scratch.path().join("config.yaml");
    fs::write(
        &config,
        format!(
            r#"schemaVersion: "2.0"
benchmark:
  model: mock-model
  endpoint: {{type: chat, url: http://127.0.0.1:9}}
  dataset: {{type: file, path: {trace_path}, format: single_turn}}
  phases: {{type: concurrency, requests: 1, concurrency: 1}}
"#
        ),
    )
    .unwrap();
    let selections: &[&[&str]] = &[
        &[
            "--input-file",
            trace_path,
            "--custom-dataset-type",
            "single_turn",
        ],
        &["--public-dataset", "sharegpt"],
        &["--hf-dataset", "owner/dataset"],
        &[
            "--public-dataset",
            "weka_hf",
            "--hf-weka-dataset",
            "owner/dataset",
        ],
        &["--hf-mooncake-dataset", "owner/dataset"],
    ];
    for with_config in [false, true] {
        // No selecting flag with --config: the document's own single file
        // dataset is external too, so the same group rule refuses it.
        let cases = selections
            .iter()
            .copied()
            .chain(with_config.then_some(&[] as &[&str]));
        for selection in cases {
            let artifacts = tempfile::tempdir().unwrap();
            let mut flags = selection.to_vec();
            flags.extend(["--seq-dist", "32,8:100"]);
            let output = if with_config {
                run_config_profile(&config, artifacts.path(), &flags)
            } else {
                run_profile(artifacts.path(), &flags)
            };
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{selection:?}: {stderr}");
            // The user-facing refusal is `compile_profile_inner`'s whole
            // synthetic-only flag-group rule, which runs before the dataset
            // lowering: `--seq-dist` is one member of that group, so the
            // message names the group rather than the flag. The lowering's own
            // `--seq-dist` guard stays the backstop for direct callers and is
            // covered by `canonical_options::dataset`'s unit tests.
            assert!(
                stderr.contains(
                    "synthetic prompt/media/conversation shaping options are not supported \
                     by file or public datasets"
                ),
                "config={with_config}, {selection:?}: {stderr}"
            );
            assert!(!artifacts.path().join("aiperf-v2.json").exists());
        }
    }
}

#[test]
fn sequence_distribution_probability_sum_matches_sampler_tolerance_at_cli_boundary() {
    let accepted_artifacts = tempfile::tempdir().unwrap();
    let accepted = run_profile(
        accepted_artifacts.path(),
        &["--sequence-distribution", "10,20:50;30,40:50.00005"],
    );
    assert!(
        accepted.status.success(),
        "sum inside the sampler tolerance must reach execution: {}",
        String::from_utf8_lossy(&accepted.stderr)
    );

    let rejected_artifacts = tempfile::tempdir().unwrap();
    let rejected = run_profile(
        rejected_artifacts.path(),
        &["--sequence-distribution", "10,20:50;30,40:50.001"],
    );
    let stderr = String::from_utf8_lossy(&rejected.stderr);
    assert!(
        !rejected.status.success(),
        "sum outside the sampler tolerance must be rejected"
    );
    assert!(
        stderr.contains("--sequence-distribution probabilities must sum to 100"),
        "{stderr}"
    );
    assert!(!rejected_artifacts.path().join("aiperf-v2.json").exists());
}

#[test]
#[ignore = "requires ffmpeg on PATH; run explicitly with --ignored"]
fn synthetic_media_and_prompt_options_project_with_python_normalization() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--prompt-batch-size",
            "3",
            "--num-prefix-prompts",
            "4",
            "--prefix-prompt-length",
            "32",
            "--random-range-ratio",
            "0.25",
            // Ratio mode requires an explicitly authored fixed OSL — the
            // oracle's `--random-range-ratio requires --osl to be set
            // explicitly` — and the plan carries no default OSL to
            // satisfy the gate. The CLI's default ISL remains valid.
            "--osl",
            "128",
            "--random-corpus-style",
            "sglang",
            "--audio-length-mean",
            "1.5",
            "--audio-batch-size",
            "2",
            "--audio-depths",
            "8,16",
            "--audio-sample-rates",
            "16000,48",
            "--audio-num-channels",
            "2",
            "--video-width",
            "64",
            "--video-height",
            "32",
            "--video-batch-size",
            "2",
            "--video-audio-depth",
            "24",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let dataset = &resolved_input(artifacts.path())["datasets"][0];
    assert_eq!(dataset["prompts"]["batch_size"], 3);
    assert_eq!(dataset["prompts"]["random_range_ratio"], 0.25);
    assert_eq!(dataset["prompts"]["random_corpus_style"], "sglang");
    assert_eq!(
        dataset["prompts"]["osl"],
        json!({"mean": 128.0, "stddev": 0.0})
    );
    assert_eq!(
        dataset["prefix_prompts"],
        json!({"length": 32, "pool_size": 4})
    );
    assert_eq!(dataset["audio"]["batch_size"], 2);
    assert_eq!(dataset["audio"]["depths"], json!([8, 16]));
    assert_eq!(dataset["audio"]["sample_rates"], json!([16.0, 48.0]));
    assert_eq!(dataset["audio"]["channels"], 2);
    assert_eq!(dataset["video"]["batch_size"], 2);
    assert_eq!(dataset["video"]["audio"]["depth"], 24);
}

/// Ratio mode refuses missing or sub-one YAML ISLs and explicit zero CLI ISL,
/// while retaining the CLI's default, including with SGLang media.
#[test]
fn random_range_ratio_requires_positive_expected_isl_for_yaml_and_cli() {
    for authored_isl in [None, Some(0.0), Some(0.5)] {
        let scratch = tempfile::tempdir().unwrap();
        let config = scratch.path().join("ratio.yaml");
        let isl_line = authored_isl.map_or(String::new(), |value| format!("      isl: {value}\n"));
        fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: builtin}}\n  endpoint: {{type: chat, url: http://127.0.0.1:9}}\n  dataset:\n    type: synthetic\n    entries: 1\n    prompts:\n{isl_line}      osl: 128\n      randomRangeRatio: 0.25\n      randomCorpusStyle: sglang\n    images: {{batchSize: 1, width: 4, height: 3}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
            ),
        )
        .unwrap();
        let yaml_artifacts = tempfile::tempdir().unwrap();
        let yaml = run_config_profile(&config, yaml_artifacts.path(), &[]);
        let yaml_stderr = String::from_utf8_lossy(&yaml.stderr);
        assert!(!yaml.status.success(), "YAML must refuse: {yaml_stderr}");
        assert!(
            yaml_stderr
                .contains("random_range_ratio requires an expected input length of at least 1"),
            "YAML: {yaml_stderr}"
        );
        assert!(!yaml_artifacts.path().join("aiperf-v2.json").exists());
    }
    let cli_artifacts = tempfile::tempdir().unwrap();
    let cli = run_profile(
        cli_artifacts.path(),
        &[
            "--random-range-ratio",
            "0.25",
            "--random-corpus-style",
            "sglang",
            "--osl",
            "128",
            "--image-batch-size",
            "1",
            "--isl",
            "0",
        ],
    );
    let cli_stderr = String::from_utf8_lossy(&cli.stderr);
    assert!(!cli.status.success(), "CLI must refuse: {cli_stderr}");
    assert!(
        cli_stderr.contains("random_range_ratio requires an expected input length of at least 1"),
        "CLI: {cli_stderr}"
    );
    assert!(!cli_artifacts.path().join("aiperf-v2.json").exists());

    let accepted_artifacts = tempfile::tempdir().unwrap();
    let accepted = run_profile(
        accepted_artifacts.path(),
        &[
            "--random-range-ratio",
            "0.25",
            "--random-corpus-style",
            "sglang",
            "--osl",
            "128",
            "--image-batch-size",
            "1",
        ],
    );
    assert!(
        accepted.status.success(),
        "default positive CLI ISL must be a non-FFmpeg positive control: {}",
        String::from_utf8_lossy(&accepted.stderr)
    );
    let dataset = &resolved_input(accepted_artifacts.path())["datasets"][0];
    assert_eq!(dataset["prompts"]["isl"]["mean"], 550.0);
    assert_eq!(dataset["prompts"]["random_range_ratio"], 0.25);
    assert_eq!(dataset["images"]["batch_size"], 1);
}

/// A media subtable a plain `format` flag shapes is left disabled
/// (the schema/Python model default `batch_size` 0), and the authored token is
/// normalized to the canonical spelling the engine's strict enum decodes. The
/// implicit `batch_size` 1 is reserved for a modality's *shape* flags.
#[test]
fn media_format_flags_normalize_and_leave_the_subtable_disabled() {
    for (flag, value, key, canonical) in [
        ("--image-format", "PNG", "images", "png"),
        ("--audio-format", "MP3", "audio", "mp3"),
        ("--video-format", "WEBM", "video", "webm"),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), &[flag, value]);
        assert!(
            output.status.success(),
            "{flag}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let media = &resolved_input(artifacts.path())["datasets"][0][key];
        assert_eq!(media["format"], canonical, "{flag}");
        assert_eq!(media["batch_size"], 0, "{flag}");
    }

    // A shape flag enables the modality at the implicit batch of 1.
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &["--image-width-mean", "64"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let images = &resolved_input(artifacts.path())["datasets"][0]["images"];
    assert_eq!(images["batch_size"], 1);
    assert_eq!(images["width"]["mean"], 64.0);
}

/// A config-authored media subtable that carries no `batchSize`
/// but which a CLI media flag then shapes must resolve to the oracle's implicit
/// batch of 1 (`apply_implicit_media_batch_override`), not the
/// model default 0 that silently drops the modality. The
/// `get_or_insert_with(default_*_spec)` path only covers a subtable that is
/// absent entirely. Executed oracle probe: authored
/// `images: {width: {mean: 100}, height: {mean: 100}}` (no `batchSize`) plus
/// `--image-format png` resolves to `batch_size: 1` in Python.
#[test]
fn config_authored_media_subtable_without_batch_size_gains_the_implicit_batch() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.json");
    let config = json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model",
        "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
        "dataset": {
            "type": "synthetic",
            "entries": 2,
            "prompts": {"isl": {"mean": 16}, "osl": {"mean": 4}},
            "images": {"width": {"mean": 100}, "height": {"mean": 100}}
        },
        "phases": {"type": "concurrency", "requests": 2, "concurrency": 1}
    }});
    fs::write(&config_path, config.to_string()).unwrap();

    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(&config_path, artifacts.path(), &["--image-format", "png"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let images = &resolved_input(artifacts.path())["datasets"][0]["images"];
    assert_eq!(
        images["batch_size"], 1,
        "the authored image subtable must gain the implicit batch of 1"
    );
    assert_eq!(images["width"]["mean"], 100.0);
    assert_eq!(images["height"]["mean"], 100.0);
    assert_eq!(images["format"], "png");

    // The control: with no CLI media flag the authored subtable stays at the
    // model default 0 (disabled), matching the oracle. The resolved input
    // projection carries only authored paths, so an unshaped subtable shows no
    // `batch_size` key at all rather than a literal `0`.
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(&config_path, artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let images = &resolved_input(artifacts.path())["datasets"][0]["images"];
    assert_eq!(images["width"]["mean"], 100.0);
    assert_eq!(
        images["batch_size"].as_u64().unwrap_or(0),
        0,
        "no CLI flag must leave the modality disabled: {images}"
    );
}

/// An authored explicit `batchSize: 0` is a deliberate disable, not an omitted
/// batch size. The oracle's `apply_implicit_media_batch_override` inspects the
/// raw YAML key and skips the implicit `1` when the authored sub-table names
/// `batch_size`/`batchSize` at all, so a media flag that shapes the sub-table
/// leaves it disabled. Executed oracle probe: authored
/// `images: {batchSize: 0, width: {mean: 100}}` plus `--image-format png`
/// resolves to `batch_size: 0` in Python; the native plan must agree.
#[test]
fn config_authored_explicit_zero_media_batch_stays_disabled() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.json");
    let config = json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model",
        "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
        "dataset": {
            "type": "synthetic",
            "entries": 2,
            "prompts": {"isl": {"mean": 16}, "osl": {"mean": 4}},
            "images": {"batchSize": 0, "width": {"mean": 100}, "height": {"mean": 100}}
        },
        "phases": {"type": "concurrency", "requests": 2, "concurrency": 1}
    }});
    fs::write(&config_path, config.to_string()).unwrap();

    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(&config_path, artifacts.path(), &["--image-format", "png"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let images = &resolved_input(artifacts.path())["datasets"][0]["images"];
    assert_eq!(
        images["batch_size"].as_u64().unwrap_or(0),
        0,
        "an authored batchSize: 0 must stay disabled: {images}"
    );
    assert_eq!(images["format"], "png");
    assert_eq!(images["width"]["mean"], 100.0);
    assert_eq!(images["height"]["mean"], 100.0);
}

/// The oracle validates the input document before constructing media overrides,
/// so a CLI batch cannot repair an authored null in a synthetic media block.
#[test]
fn config_null_media_batch_is_refused_before_cli_overrides() {
    let dir = tempfile::tempdir().unwrap();
    for (modality, batch_flag, shape_flag, shape_value, top_level) in [
        (
            "images",
            "--image-batch-size",
            "--image-format",
            "png",
            "image_batch_size",
        ),
        (
            "audio",
            "--audio-batch-size",
            "--audio-format",
            "wav",
            "audio_batch_size",
        ),
        (
            "video",
            "--video-batch-size",
            "--video-format",
            "mp4",
            "video_batch_size",
        ),
    ] {
        for same_document_batch in [false, true] {
            let mut dataset = json!({
                "type": "synthetic", "entries": 1,
                "prompts": {"isl": 16, "osl": 4},
                (modality): {"batchSize": null}
            });
            if same_document_batch {
                dataset[top_level] = json!(0);
            }
            let config_path = dir
                .path()
                .join(format!("{modality}-{same_document_batch}.json"));
            fs::write(&config_path, json!({"schemaVersion": "2.0", "benchmark": {
                "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
                "dataset": dataset,
                "phases": {"type": "concurrency", "requests": 1, "concurrency": 1}
            }}).to_string()).unwrap();
            for extra in [
                &[][..],
                &[batch_flag, "0"][..],
                &[batch_flag, "2"][..],
                &[shape_flag, shape_value][..],
            ] {
                let artifacts = tempfile::tempdir().unwrap();
                let output = run_config_profile(&config_path, artifacts.path(), extra);
                let stderr = String::from_utf8_lossy(&output.stderr);
                assert!(
                    !output.status.success(),
                    "{modality} null must be refused: {stderr}"
                );
                assert!(
                    stderr.contains(&format!(
                        "synthetic {modality}.batchSize must be a u32, not null"
                    )),
                    "{modality}: {stderr}"
                );
                assert!(!artifacts.path().join("aiperf-v2.json").exists());
            }
        }
    }
}

/// A lone `--audio-length-stddev` /
/// `--image-{width,height}-stddev` against a config whose synthetic dataset
/// authors no such block must be refused, not silently accepted with the model
/// default mean. The oracle deep-merges the converter override onto a document
/// with no `length`/dimension to supply the mean, and validation fails
/// (`length.normal.mean Field required`, pinned ai-dynamo/aiperf @ 62510dc2b).
#[test]
fn lone_media_stddev_without_an_authored_block_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("config.json");
    let config = json!({"schemaVersion": "2.0", "benchmark": {
        "model": "mock-model",
        "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
        "dataset": {
            "type": "synthetic",
            "entries": 2,
            "prompts": {"isl": {"mean": 16}, "osl": {"mean": 4}}
        },
        "phases": {"type": "concurrency", "requests": 2, "concurrency": 1}
    }});
    fs::write(&config_path, config.to_string()).unwrap();

    let cases: [(&[&str], &str); 6] = [
        (
            &["--audio-length-stddev", "5"],
            "audio-length stddev requires a mean",
        ),
        (
            &["--image-width-stddev", "5"],
            "image-width stddev requires a mean",
        ),
        (
            &["--image-height-stddev", "5"],
            "image-height stddev requires a mean",
        ),
        // The refusal must consider the modality's whole overlay set, not
        // whichever overlay lands first: the sibling dimension's mean
        // materializes the subtable before the lone stddev is applied, so a
        // per-overlay `is_none()` check would silently accept the default mean.
        (
            &["--image-width-mean", "100", "--image-height-stddev", "5"],
            "image-height stddev requires a mean",
        ),
        (
            &["--image-height-mean", "100", "--image-width-stddev", "5"],
            "image-width stddev requires a mean",
        ),
        (
            &["--audio-format", "wav", "--audio-length-stddev", "5"],
            "audio-length stddev requires a mean",
        ),
    ];
    for (args, needle) in cases {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_config_profile(&config_path, artifacts.path(), args);
        assert!(
            !output.status.success(),
            "{args:?} must be refused, not silently accepted"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(needle), "{args:?}: {stderr}");
    }
}

/// A *scalar*-authored audio length (`audio: {length: 3}`) plus a lone
/// `--audio-length-stddev 5` is **refused**, not accepted. The scalar lowers to
/// `{value: 3}` and the overlay writes `stddev` beside it without converting
/// `value` to `mean`, so the engine's `DistributionSpec` dispatches on the
/// `stddev` key to `NormalDistributionSpec` and rejects the residual `value`.
/// The oracle refuses the same input (`length.normal.mean Field required`), so
/// the outcome is parity and only the diagnostic differs.
///
/// The *dict* case (`audio: {batchSize: 2}` with no `length`) is the accepted
/// divergence: the resolved subtable carries the model-default
/// `{mean: 10, stddev: 0}`, so the overlay's stddev lands beside a real mean.
#[test]
fn scalar_authored_audio_length_with_a_lone_stddev_is_refused() {
    let dir = tempfile::tempdir().unwrap();

    let scalar_path = dir.path().join("scalar.json");
    fs::write(
        &scalar_path,
        json!({"schemaVersion": "2.0", "benchmark": {
            "model": "mock-model",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
            "dataset": {
                "type": "synthetic",
                "entries": 2,
                "prompts": {"isl": {"mean": 16}, "osl": {"mean": 4}},
                "audio": {"length": 3}
            },
            "phases": {"type": "concurrency", "requests": 2, "concurrency": 1}
        }})
        .to_string(),
    )
    .unwrap();

    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(
        &scalar_path,
        artifacts.path(),
        &["--audio-length-stddev", "5"],
    );
    assert!(
        !output.status.success(),
        "a lone stddev against a scalar-authored length must be refused"
    );
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        combined.contains("unknown field `value`"),
        "expected the engine's mixed-distribution decode error: {combined}"
    );

    // Control: the scalar-authored subtable alone is accepted and resolves to
    // the authored scalar.
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(&scalar_path, artifacts.path(), &[]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        resolved_input(artifacts.path())["datasets"][0]["audio"]["length"]["value"],
        3.0
    );

    // The dict case is the divergence: a present-but-meanless subtable gains the
    // model-default mean, so the same lone stddev is accepted.
    let dict_path = dir.path().join("dict.json");
    fs::write(
        &dict_path,
        json!({"schemaVersion": "2.0", "benchmark": {
            "model": "mock-model",
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
            "dataset": {
                "type": "synthetic",
                "entries": 2,
                "prompts": {"isl": {"mean": 16}, "osl": {"mean": 4}},
                "audio": {"batchSize": 2}
            },
            "phases": {"type": "concurrency", "requests": 2, "concurrency": 1}
        }})
        .to_string(),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(
        &dict_path,
        artifacts.path(),
        &["--audio-length-stddev", "5"],
    );
    assert!(
        output.status.success(),
        "the present-but-meanless dict case is the accepted divergence: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn uuid_strip_rejects_non_file_and_multi_turn_targets_before_execution() {
    let synthetic = tempfile::tempdir().unwrap();
    let output = run_profile(synthetic.path(), &["--uuid-and-strip"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("file"));

    let artifacts = tempfile::tempdir().unwrap();
    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"turns\":[{\"text\":\"hello\"}]}\n").unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "multi_turn",
            "--uuid-and-strip",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("multi_turn"));
}

#[test]
fn uuid_strip_projects_into_single_turn_load_and_compose_options() {
    let artifacts = tempfile::tempdir().unwrap();
    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "single_turn",
            "--uuid-and-strip",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let input = resolved_input(artifacts.path());
    assert_eq!(input["endpoint"]["uuid_and_strip"], true);
    assert_eq!(
        input["datasets"][0]["options"],
        json!({"uuid_and_strip": true})
    );
}

/// An environment-valued `endpoint.type` gates `--uuid-and-strip` by the
/// type the run actually executes: the profile gates classify the
/// environment-substituted document, exactly like `aiperf config validate`
/// (`analyze_config_v2_source`) and the oracle's loader (which substitutes
/// values on the parsed tree ahead of validation). The gate reads the
/// substituted value, so a `${...}` type that resolves to `chat` is admitted.
#[test]
fn uuid_strip_environment_expanded_endpoint_type_gates_like_validate() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();
    let config = fixture_dir.path().join("environment-endpoint-type.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint:\n    url: \"127.0.0.1:9\"\n    type: ${{UUID_STRIP_ENDPOINT_TYPE}}\n  dataset:\n    type: file\n    format: single_turn\n    path: {}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
            input.display()
        ),
    )
    .unwrap();
    let profile = |value: &str| {
        let artifacts = tempfile::tempdir().unwrap();
        let mut command = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )));
        command
            .args(["profile", "--config"])
            .arg(&config)
            .args([
                "--tokenizer",
                "builtin",
                "--dry-run",
                "--dry-run-clock",
                "sim",
                "--output-artifact-dir",
            ])
            .arg(artifacts.path())
            .arg("--uuid-and-strip")
            .env("UUID_STRIP_ENDPOINT_TYPE", value);
        (command.output().expect("spawn native profile"), artifacts)
    };
    // The chat-valued variable admits the chat-only flag and the run
    // executes with the strip projected — the raw-tree read rejected the
    // placeholder as a non-chat type.
    let (output, artifacts) = profile("chat");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let resolved = resolved_input(artifacts.path());
    assert_eq!(resolved["endpoint"]["uuid_and_strip"], true);
    // A non-chat value drives the same gate to rejection: the gate reads
    // the substituted value, not the placeholder's presence.
    let (output, _) = profile("embeddings");
    assert_eq!(
        output.status.code(),
        Some(1),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--uuid-and-strip is only supported by the chat endpoint"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    // `config validate` accepts the same file once substituted.
    let validate = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate"])
    .arg(&config)
    .env("UUID_STRIP_ENDPOINT_TYPE", "chat")
    .output()
    .expect("spawn native config validate");
    assert!(
        validate.status.success(),
        "{}",
        String::from_utf8_lossy(&validate.stderr)
    );
}

#[test]
fn uuid_strip_preserves_an_explicit_uuid_only_runtime_request_content() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    let bodies = Arc::new(Mutex::new(Vec::<Value>::new()));
    let captured = Arc::clone(&bodies);
    let server = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while captured.lock().unwrap().is_empty() && std::time::Instant::now() < deadline {
            let (mut stream, _) = match listener.accept() {
                Ok(value) => value,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                    continue;
                }
                Err(error) => panic!("accept request: {error}"),
            };
            let mut bytes = Vec::new();
            let mut chunk = [0_u8; 4096];
            let header_end = loop {
                let count = stream.read(&mut chunk).unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
                if let Some(index) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                    break index + 4;
                }
            };
            let headers = String::from_utf8_lossy(&bytes[..header_end]);
            let content_length = headers
                .lines()
                .find_map(|line| {
                    line.to_ascii_lowercase()
                        .strip_prefix("content-length:")?
                        .trim()
                        .parse::<usize>()
                        .ok()
                })
                .unwrap();
            while bytes.len() < header_end + content_length {
                let count = stream.read(&mut chunk).unwrap();
                assert!(count > 0);
                bytes.extend_from_slice(&chunk[..count]);
            }
            captured.lock().unwrap().push(
                serde_json::from_slice(&bytes[header_end..header_end + content_length]).unwrap(),
            );
            let response = br#"{"object":"chat.completion","choices":[{"message":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":1,"completion_tokens":1}}"#;
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", response.len()).unwrap();
            stream.write_all(response).unwrap();
        }
    });

    let artifacts = tempfile::tempdir().unwrap();
    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"session_id\":\"s\",\"image_uuids\":[\"u\"]}\n").unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args([
        "profile",
        "--model",
        "mock-model",
        "--tokenizer",
        "builtin",
        "--url",
        &url,
        "--endpoint-type",
        "chat",
        "--connection-reuse-strategy",
        "never",
        "--input-file",
        input.to_str().unwrap(),
        "--custom-dataset-type",
        "single_turn",
        "--uuid-and-strip",
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--no-server-metrics",
        "--output-artifact-dir",
        artifacts.path().to_str().unwrap(),
    ])
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    server.join().unwrap();
    let bodies = bodies.lock().unwrap();
    assert_eq!(bodies.len(), 1);
    let image_urls = |body: &Value| {
        body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|message| message["content"].as_array().into_iter().flatten())
            .filter(|part| part["uuid"] == "u")
            .map(|part| part["image_url"]["url"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(image_urls(&bodies[0]), vec![String::new()]);
}

#[test]
fn system_prompt_overlays_config_dataset_without_replacing_other_fields() {
    let fixtures = tempfile::tempdir().unwrap();
    let yaml_prompt = fixtures.path().join("authored-system.txt");
    // A higher-layer CLI source must replace this path without opening it.
    assert!(!yaml_prompt.exists());
    let cli_prompt = fixtures.path().join("cli-system.txt");
    let cli_file_text = "CLI file system.\n";
    fs::write(&cli_prompt, cli_file_text).unwrap();
    for authored in ["absent", "inline", "file"] {
        let mut dataset = json!({
            "type": "synthetic", "entries": 5,
            "prompts": {"isl": 8, "osl": 4}
        });
        match authored {
            "inline" => dataset["system_prompt"] = json!("Authored inline system."),
            "file" => dataset["system_prompt_file"] = json!(yaml_prompt),
            _ => {}
        }
        let config = fixtures.path().join(format!("{authored}.json"));
        fs::write(&config, json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model",
                "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
                "dataset": dataset,
                "phases": [{"name": "profiling", "kind": "profiling", "type": "concurrency", "concurrency": 1, "requests": 2}]
            }
        }).to_string()).unwrap();
        for (flag, value, expected) in [
            (
                "--system-prompt",
                " CLI inline system.\n",
                " CLI inline system.\n",
            ),
            (
                "--system-prompt-file",
                cli_prompt.to_str().unwrap(),
                cli_file_text,
            ),
        ] {
            let artifact = tempfile::tempdir().unwrap();
            let output = run_profile(
                artifact.path(),
                &["--config", config.to_str().unwrap(), flag, value],
            );
            assert!(
                output.status.success(),
                "{authored}/{flag}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let input = resolved_input(artifact.path());
            let selected = &input["datasets"][0];
            assert_eq!(selected["system_prompt"], expected, "{authored}/{flag}");
            assert_eq!(selected["entries"], 5, "{authored}/{flag}");
            assert!(selected.get("system_prompt_file").is_none());
        }
    }
}

#[test]
fn system_prompt_files_resolve_authored_aliases_without_leaking_paths() {
    let fixtures = tempfile::tempdir().unwrap();
    let prompt = fixtures.path().join("authored system.txt");
    fs::write(&prompt, "Authored file system.\n").unwrap();
    for key in ["system_prompt_file", "systemPromptFile"] {
        for plural in [false, true] {
            let mut dataset = json!({
                "type": "synthetic", "name": "prompts", "entries": 5,
                "prompts": {"isl": 8, "osl": 4}
            });
            dataset[key] = json!(prompt);
            let mut config = json!({
                "schemaVersion": "2.0",
                "benchmark": {
                    "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
                    "phases": {"type": "concurrency", "concurrency": 1, "requests": 2}
                }
            });
            if plural {
                config["benchmark"]["datasets"] = json!([dataset]);
            } else {
                config["benchmark"]["dataset"] = dataset;
            }
            let path = fixtures.path().join(format!("{key}-{plural}.json"));
            fs::write(&path, config.to_string()).unwrap();
            let artifact = tempfile::tempdir().unwrap();
            let output = run_profile(artifact.path(), &["--config", path.to_str().unwrap()]);
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let input = resolved_input(artifact.path());
            let selected = &input["datasets"][0];
            assert_eq!(selected["system_prompt"], "Authored file system.\n");
            assert_eq!(selected["entries"], 5);
            assert!(selected.get("system_prompt_file").is_none());
        }
    }
}

#[test]
fn system_prompt_files_reject_conflicting_or_invalid_winning_sources() {
    let fixtures = tempfile::tempdir().unwrap();
    let cases = vec![
        ("blank", Some(Vec::from(b" \n")), false),
        ("utf8", Some(vec![0xff]), false),
        ("missing", None, false),
        ("conflict", Some(Vec::from(b"file prompt")), true),
    ];
    #[cfg(unix)]
    let cases = {
        let mut cases = cases;
        let target = fixtures.path().join("target.txt");
        fs::write(&target, "private prompt").unwrap();
        std::os::unix::fs::symlink(&target, fixtures.path().join("symlink.txt")).unwrap();
        cases.push(("symlink", None, false));
        cases
    };
    for (name, bytes, inline) in cases {
        let prompt = fixtures.path().join(format!("{name}.txt"));
        if let Some(bytes) = bytes {
            fs::write(&prompt, bytes).unwrap();
        }
        let mut dataset = json!({"type": "synthetic", "system_prompt_file": prompt, "prompts": {"isl": 8, "osl": 4}});
        if inline {
            dataset["system_prompt"] = json!("inline prompt");
        }
        let path = fixtures.path().join(format!("{name}.json"));
        fs::write(&path, json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model", "endpoint": {"type": "chat", "url": "http://127.0.0.1:8000"},
                "dataset": dataset,
                "phases": {"type": "concurrency", "concurrency": 1, "requests": 2}
            }
        }).to_string()).unwrap();
        let artifact = tempfile::tempdir().unwrap();
        let output = run_profile(artifact.path(), &["--config", path.to_str().unwrap()]);
        assert!(!output.status.success(), "{name} must fail");
        let stderr = String::from_utf8_lossy(&output.stderr);
        if name == "blank" {
            assert!(stderr.contains(prompt.to_str().unwrap()), "{stderr}");
        }
        assert!(
            stderr.contains(if inline {
                "conflicts"
            } else {
                "system prompt file"
            }),
            "{stderr}"
        );
    }
}

#[test]
fn cache_bust_and_entry_precedence_apply_to_direct_datasets() {
    let synthetic = tempfile::tempdir().unwrap();
    let output = run_profile(
        synthetic.path(),
        &["--cache-bust", "system_prefix", "--request-count", "7"],
    );
    assert!(output.status.success());
    let dataset = &resolved_input(synthetic.path())["datasets"][0];
    assert_eq!(dataset["entries"], 7);
    assert_eq!(
        dataset["prompts"]["cache_bust"],
        json!({"target":"system_prefix"})
    );

    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();
    let file = tempfile::tempdir().unwrap();
    let output = run_profile(
        file.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "single_turn",
            "--request-count",
            "9",
            "--num-conversations",
            "5",
            "--num-dataset-entries",
            "3",
        ],
    );
    assert!(output.status.success());
    assert_eq!(resolved_input(file.path())["datasets"][0]["entries"], 3);
}

#[test]
fn cache_bust_media_uuids_routes_from_cli_and_yaml_without_losing_target() {
    let synthetic = tempfile::tempdir().unwrap();
    let output = run_profile(
        synthetic.path(),
        &["--cache-bust", "system_suffix", "--cache-bust-media-uuids"],
    );
    assert!(output.status.success());
    assert_eq!(
        resolved_input(synthetic.path())["datasets"][0]["prompts"]["cache_bust"],
        json!({"target":"system_suffix", "media_uuids":true})
    );

    let input_dir = tempfile::tempdir().unwrap();
    let input = input_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();
    let file = tempfile::tempdir().unwrap();
    let output = run_profile(
        file.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "single_turn",
            "--cache-bust",
            "system_suffix",
            "--cache-bust-media-uuids",
        ],
    );
    assert!(output.status.success());
    assert_eq!(
        resolved_input(file.path())["datasets"][0]["cache_bust"],
        json!({"target":"system_suffix", "media_uuids":true})
    );

    let fixture_dir = tempfile::tempdir().unwrap();
    let config = fixture_dir.path().join("config.yaml");
    fs::write(
        &config,
        r#"benchmark:
  model: test-model
  endpoint: {type: chat, url: http://localhost:8000}
  datasets:
    - type: synthetic
      name: cache-bust-test
      prompts:
        isl: 32
        cache_bust: {target: first_turn_prefix, mediaUuids: true}
  phases:
    - type: concurrency
      concurrency: 1
      requests: 1
"#,
    )
    .unwrap();
    let authored = tempfile::tempdir().unwrap();
    let output = run_profile(authored.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        resolved_input(authored.path())["datasets"][0]["prompts"]["cache_bust"],
        json!({"target":"first_turn_prefix", "media_uuids":true})
    );

    fs::write(
        &config,
        r#"benchmark:
  model: test-model
  endpoint: {type: chat, url: http://localhost:8000}
  datasets:
    - type: synthetic
      name: cache-bust-test
      prompts:
        isl: 32
        cache_bust: {target: system_prefix}
  phases:
    - type: concurrency
      concurrency: 1
      requests: 1
"#,
    )
    .unwrap();
    let overlaid = tempfile::tempdir().unwrap();
    let output = run_profile(
        overlaid.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--cache-bust-media-uuids",
        ],
    );
    assert!(output.status.success());
    assert_eq!(
        resolved_input(overlaid.path())["datasets"][0]["prompts"]["cache_bust"],
        json!({"target":"system_prefix", "media_uuids":true})
    );

    fs::write(
        &config,
        r#"benchmark:
  model: test-model
  endpoint: {type: chat, url: http://localhost:8000}
  datasets:
    - type: synthetic
      name: cache-bust-test
      prompts:
        isl: 32
        cache_bust: {target: system_suffix, mediaUuids: true}
  phases:
    - type: concurrency
      concurrency: 1
      requests: 1
"#,
    )
    .unwrap();
    let target_only = tempfile::tempdir().unwrap();
    let output = run_profile(
        target_only.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--cache-bust",
            "first_turn_prefix",
        ],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        resolved_input(target_only.path())["datasets"][0]["prompts"]["cache_bust"],
        json!({"target":"first_turn_prefix", "media_uuids":true}),
        "a target-only CLI override must preserve YAML media enablement"
    );
}

#[test]
fn fixed_offsets_are_materialized_for_timestamped_replay() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    fs::write(
        &trace,
        concat!(
            "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20}\n",
            "{\"session_id\":\"b\",\"timestamp\":7,\"input_length\":20}\n",
            "{\"session_id\":\"c\",\"timestamp\":11,\"input_length\":20}\n",
        ),
    )
    .unwrap();
    let fixed = tempfile::tempdir().unwrap();
    let output = run_profile_without_concurrency(
        fixed.path(),
        &[
            "--input-file",
            trace.to_str().unwrap(),
            "--custom-dataset-type",
            "mooncake_trace",
            "--fixed-schedule",
            "--fixed-schedule-start-offset",
            "7",
            "--fixed-schedule-end-offset",
            "11",
        ],
    );
    assert!(output.status.success());
    let phase = &resolved_input(fixed.path())["phases"][0];
    assert_eq!(phase["type"], "fixed_schedule");
    assert_eq!(phase["start_offset"], 7);
    assert_eq!(phase["end_offset"], 11);
}

#[test]
fn timestamped_trace_auto_promotes_and_no_fixed_schedule_vetoes() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    fs::write(
        &trace,
        concat!(
            "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20,\"output_length\":2}\n",
            "{\"session_id\":\"b\",\"timestamp\":7,\"input_length\":20,\"output_length\":2}\n",
        ),
    )
    .unwrap();

    for (extra, expected) in [
        (&[][..], "fixed_schedule"),
        (&["--no-fixed-schedule"][..], "concurrency"),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec![
            "--input-file",
            trace.to_str().unwrap(),
            "--custom-dataset-type",
            "mooncake_trace",
        ];
        args.extend_from_slice(extra);
        let output = run_profile_without_concurrency(artifacts.path(), &args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            resolved_input(artifacts.path())["phases"][0]["type"],
            expected
        );
    }

    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile_without_concurrency(
        artifacts.path(),
        &[
            "--input-file",
            trace.to_str().unwrap(),
            "--custom-dataset-type",
            "mooncake_trace",
            "--concurrency",
            "1,2",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("fixed-schedule"));
}

fn write_fixed_rate_trace(path: &Path) {
    fs::write(
        path,
        concat!(
            "{\"session_id\":\"a\",\"timestamp\":0,\"input_length\":20,\"output_length\":2}\n",
            "{\"session_id\":\"b\",\"timestamp\":7,\"input_length\":20,\"output_length\":2}\n",
        ),
    )
    .unwrap();
}

fn assert_fixed_rate_rejected(extra: &[&str]) {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let artifacts = tempfile::tempdir().unwrap();
    let mut args = vec![
        "--input-file",
        trace.to_str().unwrap(),
        "--custom-dataset-type",
        "mooncake_trace",
        "--request-rate",
        "5",
    ];
    args.extend_from_slice(extra);
    let output = run_profile_without_concurrency(artifacts.path(), &args);
    assert!(
        !output.status.success(),
        "fixed profiling silently dropped rate: {extra:?}"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("--request-rate"));
    assert!(!artifacts.path().join("profile_export_aiperf.json").exists());
}

#[test]
fn fixed_rate_authoring_rejects_explicit_scalar_rate() {
    assert_fixed_rate_rejected(&["--fixed-schedule"]);
}

#[test]
fn fixed_rate_authoring_rejects_auto_promoted_scalar_rate() {
    assert_fixed_rate_rejected(&[]);
}

#[test]
fn fixed_rate_authoring_rejects_scalar_rate_with_triggered_warmup() {
    assert_fixed_rate_rejected(&["--fixed-schedule", "--warmup-request-count", "3"]);
}

fn assert_fixed_arrival_enum_accepted(pattern: &str, fixed: bool) {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let artifacts = tempfile::tempdir().unwrap();
    let mut args = vec![
        "--input-file",
        trace.to_str().unwrap(),
        "--custom-dataset-type",
        "mooncake_trace",
        "--arrival-pattern",
        pattern,
    ];
    if fixed {
        args.push("--fixed-schedule");
    }
    let output = run_profile_without_concurrency(artifacts.path(), &args);
    assert!(
        output.status.success(),
        "fixed pattern {pattern} (explicit={fixed}): {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        resolved_input(artifacts.path())["phases"][0]["type"],
        "fixed_schedule"
    );
}

#[test]
fn arrival_enum_fixed_accepts_concurrency_burst() {
    assert_fixed_arrival_enum_accepted("concurrency_burst", true);
}

#[test]
fn arrival_enum_auto_fixed_accepts_concurrency_burst() {
    assert_fixed_arrival_enum_accepted("concurrency_burst", false);
}

#[test]
fn arrival_enum_fixed_accepts_hyphenated_concurrency_burst() {
    assert_fixed_arrival_enum_accepted("concurrency-burst", true);
}

#[test]
fn arrival_enum_auto_fixed_accepts_hyphenated_concurrency_burst() {
    assert_fixed_arrival_enum_accepted("concurrency-burst", false);
}

#[test]
fn arrival_enum_fixed_accepts_case_variant() {
    assert_fixed_arrival_enum_accepted("Gamma", true);
}

#[test]
fn fixed_pattern_authoring_rejects_bogus_before_dispatch() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    for fixed in [false, true] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec![
            "--input-file",
            trace.to_str().unwrap(),
            "--custom-dataset-type",
            "mooncake_trace",
            "--arrival-pattern",
            "bogus",
        ];
        if fixed {
            args.push("--fixed-schedule");
        }
        let output = run_profile_without_concurrency(artifacts.path(), &args);
        assert!(
            !output.status.success(),
            "fixed profiling discarded an invalid arrival pattern (explicit={fixed})"
        );
        assert!(String::from_utf8_lossy(&output.stderr).contains("--arrival-pattern"));
        assert!(!artifacts.path().join("profile_export_aiperf.json").exists());
    }
}

#[test]
fn fixed_rate_authoring_keeps_independent_warmup_rate() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    for extra in [
        vec!["--fixed-schedule"],
        vec![
            "--fixed-schedule",
            "--warmup-request-count",
            "3",
            "--warmup-request-rate",
            "5",
        ],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec![
            "--input-file",
            trace.to_str().unwrap(),
            "--custom-dataset-type",
            "mooncake_trace",
        ];
        args.extend_from_slice(&extra);
        let output = run_profile_without_concurrency(artifacts.path(), &args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let input = resolved_input(artifacts.path());
        let phases = input["phases"].as_array().unwrap();
        assert_eq!(
            phases.len(),
            if extra.contains(&"--warmup-request-count") {
                2
            } else {
                1
            }
        );
        let profiling = phases.last().unwrap();
        assert_eq!(profiling["type"], "fixed_schedule");
        assert!(profiling["rate"].is_null());
        if phases.len() == 2 {
            assert_eq!(phases[0]["kind"], "warmup");
            assert_eq!(phases[0]["rate"], 5.0);
            assert_eq!(phases[0]["requests"], 3);
        } else {
            assert_eq!(phases.len(), 1);
        }
    }
}

fn write_fixed_rate_config(path: &Path, trace: &Path, rate: &str) {
    fs::write(
        path,
        format!(
            "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n  tokenizer: {{name: builtin}}\n  dataset: {{type: file, path: {}, format: mooncake_trace}}\n  phases: {{type: fixed_schedule, requests: 2{rate}}}\n",
            trace.display(),
        ),
    )
    .unwrap();
}

#[test]
fn config_no_fixed_schedule_refuses_authored_fixed_trace_kind() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let config = fixture_dir.path().join("config.yaml");
    write_fixed_rate_config(&config, &trace, "");
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile_without_concurrency(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--no-fixed-schedule"],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains(
        "These CLI flags cannot be combined with --config and would otherwise be ignored: --no-fixed-schedule."
    ));
    assert!(!artifacts.path().join("profile_export_aiperf.json").exists());

    let conflict = run_profile_without_concurrency(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--fixed-schedule",
            "--no-fixed-schedule",
        ],
    );
    assert_eq!(conflict.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("--fixed-schedule"));
    assert!(!artifacts.path().join("profile_export_aiperf.json").exists());
}

#[test]
fn config_bare_smoothness_refuses_authored_fixed_trace_kind() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let config = fixture_dir.path().join("config.yaml");
    write_fixed_rate_config(&config, &trace, "");
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile_without_concurrency(
        artifacts.path(),
        &[
            "--config",
            config.to_str().unwrap(),
            "--arrival-smoothness",
            "3",
        ],
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("--arrival-smoothness requires a rate-controlled profiling phase")
    );
    assert!(!artifacts.path().join("profile_export_aiperf.json").exists());
}

#[test]
fn config_fixed_schedule_advice_uses_yaml_not_cli_timestamp_veto() {
    let fixture = tempfile::tempdir().unwrap();
    let trace = fixture.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let config = fixture.path().join("config.yaml");
    write_fixed_rate_config(&config, &trace, "");
    for extra in [
        vec!["--fixed-schedule", "--arrival-smoothness", "3"],
        vec!["--fixed-schedule", "--request-count", "2,4"],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let mut flags = vec!["--config", config.to_str().unwrap()];
        flags.extend(extra);
        let output = run_profile_without_concurrency(artifacts.path(), &flags);
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("profiling phase in YAML"), "{stderr}");
        assert!(stderr.contains("remove --fixed-schedule"), "{stderr}");
        assert!(!stderr.contains("--no-fixed-schedule"), "{stderr}");
        assert!(!artifacts.path().join("profile_export_aiperf.json").exists());
    }
}

/// Baseten-only replay flags require a real file dataset before format
/// auto-detection. Synthetic/default and public selections cannot consume them.
#[test]
fn baseten_replay_options_require_an_actual_file_dataset() {
    for flags in [
        &["--replay-speedup", "4"][..],
        &["--no-force-min-tokens"][..],
        &["--public-dataset", "sharegpt", "--no-force-min-tokens"][..],
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(artifacts.path(), flags);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{flags:?} must refuse a non-file dataset:\n{stderr}"
        );
        assert!(
            stderr.contains("provide --input-file and --custom-dataset-type baseten_trace"),
            "{flags:?} must name the oracle's remedy:\n{stderr}"
        );
        assert!(
            !artifacts.path().join("profile_export_aiperf.json").exists(),
            "{flags:?} must not write a result"
        );
    }

    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("synthetic.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&json!({
            "schemaVersion": "2.0",
            "benchmark": {
                "model": "mock-model",
                "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
                "dataset": {
                    "type": "synthetic",
                    "entries": 1,
                    "prompts": {"isl": 8, "osl": 4}
                },
                "phases": {"type": "concurrency", "requests": 1, "concurrency": 1}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_config_profile(&config, artifacts.path(), &["--no-force-min-tokens"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("provide --input-file and --custom-dataset-type baseten_trace"),
        "Config-v2 synthetic selection must name the oracle's remedy:\n{stderr}"
    );
}

/// Every option-domain refusal whose value is decided from argv alone is a
/// usage error (`docs/rust/reference/cli-exit-codes.md`): exit `2`, not the
/// runtime-failure `1`. These validators read only the authored CLI fragment,
/// so a rejection here can never depend on a file, the environment, or cluster
/// state.
#[test]
fn argv_decided_option_domains_exit_2() {
    for (flags, expected) in [
        (&["--audio-num-channels", "5"][..], "must be 1 or 2"),
        (
            &["--request-count", "0"][..],
            "--request-count must contain positive values",
        ),
        (
            &["--request-cancellation-rate", "101"][..],
            "--request-cancellation-rate must be in [0, 100]",
        ),
        (
            &["--parameter-sweep-mode", "bogus"][..],
            "--parameter-sweep-mode must be repeated or independent",
        ),
        (
            &["--variant", "only:phases.profiling.concurrency=2"][..],
            "--variant requires at least two scenarios",
        ),
        (
            &["--request-rate", "5,inf"][..],
            "native profile numeric values requires a finite number",
        ),
        (
            &["--video-audio-num-channels", "3"][..],
            "must be 0, 1, or 2; got 3",
        ),
        (
            &[
                "--video-audio-num-channels",
                "0",
                "--video-audio-codec",
                "libopus",
            ][..],
            "--video-audio-codec requires --video-audio-num-channels",
        ),
        (&["--slice-duration", "inf"][..], "--slice-duration"),
        (
            &["--otel-flush-interval-seconds", "inf"][..],
            "--otel-flush-interval-seconds",
        ),
        (&["--audio-depths", "0"][..], "must contain positive values"),
        (
            &["--audio-sample-rates", "0"][..],
            "must contain finite positive values",
        ),
        (
            &["--trace-session-sample-ratio", "2"][..],
            "must be in (0, 1]",
        ),
        (
            &["--max-idle-gap-cap-seconds", "0"][..],
            "must be finite and positive",
        ),
        (
            &["--replay-speedup", "0"][..],
            "must be finite and positive",
        ),
        (
            &["--agent-arrival-rate-scale", "0"][..],
            "must be finite and positive",
        ),
        (&["--agent-salt", "fixed:not-a-number"][..], "--agent-salt"),
        (
            &["--agent-execution-nonce", "not-a-uuid"][..],
            "--agent-execution-nonce",
        ),
        (
            &["--network-latency-mean", "-1"][..],
            "must be finite and non-negative",
        ),
        (
            &["--network-latency-ping-interval", "0"][..],
            "must be finite and positive",
        ),
        (
            &["--inter-turn-delay-cap-seconds", "-1"][..],
            "outside the finite non-negative range",
        ),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile_without_concurrency(artifacts.path(), flags);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{flags:?} is an argv-decided invalid option value and must exit 2:\n{stderr}"
        );
        assert!(
            stderr.contains(expected),
            "{flags:?} must name its domain ({expected:?}):\n{stderr}"
        );
        assert!(
            !artifacts.path().join("profile_export_aiperf.json").exists(),
            "{flags:?} must not write a result"
        );
    }
}

/// An argv-authored codec is classified from argv even when a config is
/// present. A positive document channel count satisfies its domain; an absent
/// channel count leaves the default zero and produces the same exit `2` as the
/// no-config invocation.
#[test]
fn argv_video_audio_codec_with_config_uses_cli_provenance() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  dataset:\n    type: synthetic\n    prompts: {isl: 8, osl: 4}\nMEDIA  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for (media, expected_code) in [("", 2), ("    video: {audio: {channels: 2}}\n", 0)] {
        let fixture = tempfile::tempdir().unwrap();
        let config = fixture.path().join("video-audio.yaml");
        fs::write(&config, base.replace("MEDIA", media)).unwrap();
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_config_profile(
            &config,
            artifacts.path(),
            &["--video-audio-codec", "libopus"],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(expected_code),
            "{media}: {stderr}"
        );
        if expected_code == 2 {
            assert!(
                stderr.contains(
                    "--video-audio-codec requires --video-audio-num-channels greater than 0"
                ),
                "{stderr}"
            );
        }
    }
}

/// A Config-v2 document that authors an out-of-domain video-audio track stays a
/// document error (exit `1`, never the argv usage `2`), while the in-domain
/// sibling is accepted. The base document carries the required synthetic
/// `prompts` so decode-time lowering reaches the media-domain pass instead of
/// refusing the dataset shape first.
#[test]
fn config_video_audio_domain_failures_remain_document_errors() {
    let base = "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n  endpoint: {type: chat, url: http://localhost:8000}\n  tokenizer: {name: builtin}\n  dataset:\n    type: synthetic\n    prompts: {isl: 8, osl: 4}\n    video: {audio: {MEDIA}}\n  phases: {type: concurrency, requests: 1, concurrency: 1}\n";
    for (media, expected) in [
        (
            "channels: 5",
            "dataset.video.audio.channels must be 0, 1, or 2",
        ),
        (
            "channels: 0, codec: aac",
            "dataset.video.audio.codec is set while dataset.video.audio.channels is 0",
        ),
    ] {
        let fixture = tempfile::tempdir().unwrap();
        let config = fixture.path().join("video-audio.yaml");
        fs::write(&config, base.replace("MEDIA", media)).unwrap();
        let output = Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .args(["config", "validate"])
        .arg(&config)
        .output()
        .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{media}: {stderr}");
        assert!(stderr.contains(expected), "{media}: {stderr}");
    }
    // Accepted control: the refusal is the domain, not the media subtable.
    let fixture = tempfile::tempdir().unwrap();
    let config = fixture.path().join("video-audio-ok.yaml");
    fs::write(&config, base.replace("MEDIA", "channels: 2")).unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "validate"])
    .arg(&config)
    .output()
    .unwrap();
    assert!(
        output.status.success(),
        "in-domain channels must be accepted: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn fixed_rate_authoring_rejects_configured_fixed_rate() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let config = fixture_dir.path().join("config.yaml");
    write_fixed_rate_config(&config, &trace, ", rate: 5");
    let artifacts = tempfile::tempdir().unwrap();
    let output =
        run_profile_without_concurrency(artifacts.path(), &["--config", config.to_str().unwrap()]);
    assert!(
        !output.status.success(),
        "configured fixed profiling dropped rate"
    );
    assert!(String::from_utf8_lossy(&output.stderr).contains("rate"));
    assert!(!artifacts.path().join("profile_export_aiperf.json").exists());
}

#[test]
fn fixed_rate_authoring_keeps_configured_fixed_to_poisson_overlay() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let trace = fixture_dir.path().join("schedule.jsonl");
    write_fixed_rate_trace(&trace);
    let config = fixture_dir.path().join("config.yaml");
    write_fixed_rate_config(&config, &trace, "");
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile_without_concurrency(
        artifacts.path(),
        &["--config", config.to_str().unwrap(), "--request-rate", "5"],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let input = resolved_input(artifacts.path());
    assert_eq!(input["phases"][0]["type"], "poisson");
    assert_eq!(input["phases"][0]["rate"], 5.0);
}

#[test]
fn dataset_source_selectors_and_uuid_endpoint_type_fail_closed() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();

    let selectors = tempfile::tempdir().unwrap();
    let output = run_profile(
        selectors.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "single_turn",
            "--hf-weka-dataset",
            "org/weka",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("conflict"));

    let endpoint = tempfile::tempdir().unwrap();
    let output = run_profile(
        endpoint.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "single_turn",
            "--endpoint-type",
            "completions",
            "--uuid-and-strip",
        ],
    );
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("chat"));
}

#[test]
fn every_synthetic_only_cli_field_rejects_a_file_target() {
    let fixture_dir = tempfile::tempdir().unwrap();
    let input = fixture_dir.path().join("rows.jsonl");
    fs::write(&input, "{\"text\":\"hello\"}\n").unwrap();
    let cases: &[&[&str]] = &[
        &["--synthetic-input-tokens-mean", "4"],
        &["--synthetic-input-tokens-stddev", "1"],
        &["--prompt-batch-size", "2"],
        &["--random-range-ratio", "0.2"],
        &["--random-corpus-style", "sglang"],
        &["--num-prefix-prompts", "2"],
        &["--prefix-prompt-length", "4"],
        &["--shared-system-prompt-length", "4"],
        &["--user-context-prompt-length", "4"],
        &["--prefix-reuse-fraction", "0.5"],
        &["--prefix-reuse-ratio", "0.5"],
        &["--session-turns-mean", "2"],
        &["--session-turns-stddev", "1"],
        &["--session-turn-delay-mean", "2"],
        &["--session-turn-delay-stddev", "1"],
        &["--session-delay-ratio", "0.5"],
        &["--audio-length-mean", "1"],
        &["--audio-length-stddev", "1"],
        &["--audio-batch-size", "2"],
        &["--audio-format", "wav"],
        &["--audio-depths", "16"],
        &["--audio-sample-rates", "16"],
        &["--audio-num-channels", "1"],
        &["--image-width-mean", "16"],
        &["--image-width-stddev", "1"],
        &["--image-height-mean", "16"],
        &["--image-height-stddev", "1"],
        &["--image-batch-size", "2"],
        &["--image-format", "png"],
        &["--image-source", "noise"],
        &["--image-source-sampling", "random-with-replacement"],
        &["--video-width", "16"],
        &["--video-height", "16"],
        &["--video-duration", "1"],
        &["--video-fps", "1"],
        &["--video-format", "webm"],
        &["--video-codec", "libvpx-vp9"],
        &["--video-synth-type", "moving_shapes"],
        &["--video-audio-num-channels", "1"],
        &["--video-audio-sample-rate", "44.1"],
        &["--video-audio-codec", "libopus"],
        &["--video-batch-size", "2"],
        &["--video-audio-depth", "16"],
        &["--rankings-passages-mean", "2"],
        &["--rankings-passages-stddev", "1"],
        &["--rankings-passages-prompt-token-mean", "2"],
        &["--rankings-passages-prompt-token-stddev", "1"],
        &["--rankings-query-prompt-token-mean", "2"],
        &["--rankings-query-prompt-token-stddev", "1"],
    ];
    for case in cases {
        let artifacts = tempfile::tempdir().unwrap();
        let mut args = vec![
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "single_turn",
        ];
        args.extend_from_slice(case);
        let output = run_profile(artifacts.path(), &args);
        assert!(
            !output.status.success(),
            "synthetic-only option unexpectedly succeeded: {case:?}"
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("synthetic"),
            "missing target-aware error for {case:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

/// A `--dataset-filter` the selected catalog loader cannot apply must fail
/// closed at the native CLI boundary rather than silently benchmarking the
/// unfiltered dataset (the oracle refuses it in `PublicDatasetComposer`). The
/// native-only generic
/// `--hf-dataset` source keeps `--dataset-filter` as its documented
/// loader-option channel, so it is exempt.
#[test]
fn catalog_dataset_filter_without_loader_support_fails_closed() {
    for name in ["aimo", "sharegpt"] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &["--public-dataset", name, "--dataset-filter", "tenant=blue"],
        );
        assert!(
            !output.status.success(),
            "{name}: an unapplied filter unexpectedly succeeded"
        );
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("does not support --dataset-filter"),
            "{name}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--hf-dataset",
            "someorg/some-dataset",
            "--hf-format",
            "hf_instruction_response",
            "--dataset-filter",
            "prompt_column=question",
        ],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("does not support --dataset-filter"),
        "generic hf source must keep the filter option channel: {stderr}"
    );
}

/// A repeated `--dataset-filter` key must fail closed at the native CLI
/// boundary rather than silently keeping only the last value: the oracle
/// raises `Duplicate --dataset-filter key {key!r}` in `_parse_dataset_filters`.
/// The check is a fill-time
/// rule, so it fires for an admitted format (`exgentic`) before any download.
#[test]
fn repeated_dataset_filter_key_fails_closed() {
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--public-dataset",
            "exgentic",
            "--dataset-filter",
            "harness=claude_code",
            "--dataset-filter",
            "harness=codex",
        ],
    );
    assert!(
        !output.status.success(),
        "a repeated --dataset-filter key unexpectedly succeeded"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("Duplicate --dataset-filter key 'harness'"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

/// The Config-v2 `filters:` spelling reaches the same refusal as the CLI
/// `--dataset-filter` flag. Both lower through `lower_dataset_item`, so a
/// filter the selected loader cannot apply must fail closed at the native
/// binary boundary for the document origin too.
#[test]
fn config_v2_dataset_filter_without_loader_support_fails_closed() {
    let artifacts = tempfile::tempdir().unwrap();
    let config = artifacts.path().join("public-aimo.yaml");
    fs::write(
        &config,
        concat!(
            "schemaVersion: \"2.0\"\n",
            "benchmark:\n",
            "  model: mock-model\n",
            "  endpoint: {url: http://127.0.0.1:59999, type: chat}\n",
            "  tokenizer: {name: builtin}\n",
            "  dataset:\n",
            "    type: public\n",
            "    dataset: aimo\n",
            "    filters: {tenant: blue}\n",
            "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
        ),
    )
    .unwrap();
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["profile", "--config", &config.to_string_lossy()])
    .arg("--artifact-dir")
    .arg(artifacts.path())
    .output()
    .expect("spawn native profile --config");
    assert!(
        !output.status.success(),
        "a Config-v2 unapplied filter unexpectedly succeeded"
    );
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("does not support --dataset-filter"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
