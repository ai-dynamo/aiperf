// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-path coverage for every catalog format whose loader is
//! source-agnostic.
//!
//! `hf_instruction_response`, `hf_conversation`, `spec_bench`, and
//! `mooncake_hf` are catalog entries, but none of their loaders fetches from a
//! catalog: each reads rows through `load_public_rows`, whose
//! `jsonl_or_json_rows` branch takes a local path
//! (`aiperf-workloads` Hugging Face dataset loader). The config layer is the
//! only thing that kept them off a local file, so a user could not benchmark
//! these formats from their own data at all.
//!
//! These runs drive the real native binary end to end. `--dry-run` still builds
//! the dataset (the phase issues requests from the composed conversations), so a
//! load or compose failure fails the run; the resolved `input_config` summary
//! pins that the format reached the wire as a file dataset.

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;

/// One `aiperf profile` run against a local file, with the dry-run transport
/// and the simulated clock so the run is deterministic and needs no server.
fn run_profile(artifact_dir: &Path, extra: &[&str]) -> Output {
    run_profile_env(artifact_dir, extra, &[])
}

fn run_profile_env(artifact_dir: &Path, extra: &[&str], environment: &[(&str, &str)]) -> Output {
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
        "--concurrency",
        "1",
        "--request-count",
        "2",
        "--output-artifact-dir",
        artifact_dir.to_str().expect("UTF-8 artifact path"),
    ]);
    command
        .args(extra)
        .envs(environment.iter().copied())
        .output()
        .expect("spawn native profile")
}

fn diagnostic(output: &Output) -> String {
    format!(
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// The resolved `input_config` summary the run wrote into its artifact
/// directory.
fn resolved_input(artifact_dir: &Path) -> Value {
    fs::read_dir(artifact_dir)
        .expect("read artifact directory")
        .filter_map(Result::ok)
        .filter_map(|entry| fs::read(entry.path()).ok())
        .filter_map(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .find_map(|document| document.get("input_config").cloned())
        .expect("find resolved input_config summary")
}

/// One local-file fixture per format, in the shape that format's composer
/// reads. The two Hugging Face composers require a column option, which a file
/// dataset can only receive through `--dataset-filter`; the other two read no
/// required option.
struct Case {
    format: &'static str,
    rows: &'static str,
    filters: &'static [&'static str],
}

const CASES: &[Case] = &[
    Case {
        format: "hf_instruction_response",
        rows: concat!(
            "{\"instruction\": \"Explain a four-stroke engine.\", \"response\": \"Intake, compression, power, exhaust.\"}\n",
            "{\"instruction\": \"What is a tokenizer?\", \"response\": \"It maps text to token ids.\"}\n",
        ),
        filters: &["prompt_column=instruction"],
    },
    Case {
        format: "hf_conversation",
        rows: concat!(
            "{\"messages\": [{\"role\": \"user\", \"content\": \"Explain a four-stroke engine.\"}, ",
            "{\"role\": \"assistant\", \"content\": \"Intake, compression, power, exhaust.\"}]}\n",
            "{\"messages\": [{\"role\": \"user\", \"content\": \"What is a tokenizer?\"}, ",
            "{\"role\": \"assistant\", \"content\": \"It maps text to token ids.\"}]}\n",
        ),
        filters: &["conversation_column=messages"],
    },
    Case {
        format: "spec_bench",
        rows: concat!(
            "{\"turns\": [\"Explain a four-stroke engine.\", \"Intake, compression, power, exhaust.\"]}\n",
            "{\"turns\": [\"What is a tokenizer?\", \"It maps text to token ids.\"]}\n",
        ),
        filters: &[],
    },
    Case {
        format: "mooncake_hf",
        rows: concat!(
            "{\"session_id\": \"s1\", \"messages\": [{\"role\": \"user\", \"content\": \"Explain a four-stroke engine.\"}, ",
            "{\"role\": \"assistant\", \"content\": \"Intake, compression, power, exhaust.\"}], \"output_length\": 16}\n",
            "{\"session_id\": \"s2\", \"messages\": [{\"role\": \"user\", \"content\": \"What is a tokenizer?\"}, ",
            "{\"role\": \"assistant\", \"content\": \"It maps text to token ids.\"}], \"output_length\": 16}\n",
        ),
        filters: &[],
    },
];

fn write_rows(dir: &Path, case: &Case) -> std::path::PathBuf {
    let path = dir.join(format!("{}.jsonl", case.format));
    fs::write(&path, case.rows).expect("write fixture");
    path
}

/// Every source-agnostic catalog format loads a local JSONL through the CLI
/// file route, including `spec_bench` and `mooncake_hf`.
#[test]
fn every_source_agnostic_catalog_format_loads_from_a_local_file() {
    for case in CASES {
        let artifacts = tempfile::tempdir().unwrap();
        let fixtures = tempfile::tempdir().unwrap();
        let input = write_rows(fixtures.path(), case);

        let mut extra = vec![
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            case.format,
        ];
        for filter in case.filters {
            extra.push("--dataset-filter");
            extra.push(filter);
        }

        let output = run_profile(artifacts.path(), &extra);
        assert!(
            output.status.success(),
            "{} must load from a local file: {}",
            case.format,
            diagnostic(&output)
        );

        let resolved = resolved_input(artifacts.path());
        assert_eq!(resolved["datasets"][0]["type"], "file", "{}", case.format);
        assert_eq!(
            resolved["datasets"][0]["format"], case.format,
            "{}",
            case.format
        );
    }
}

/// The Config-v2 file grammar selects the two formats that need no required
/// option, `spec_bench` and `mooncake_hf`.
#[test]
fn config_file_selects_spec_bench_and_mooncake_hf() {
    for case in CASES
        .iter()
        .filter(|case| case.filters.is_empty() && case.format != "hf")
    {
        let artifacts = tempfile::tempdir().unwrap();
        let fixtures = tempfile::tempdir().unwrap();
        let input = write_rows(fixtures.path(), case);
        let config = fixtures.path().join(format!("{}.yaml", case.format));
        fs::write(
            &config,
            format!(
                "schemaVersion: \"2.0\"\n\
                 benchmark:\n\
                 \x20 model: mock-model\n\
                 \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:9\"}}\n\
                 \x20 tokenizer: {{name: builtin}}\n\
                 \x20 dataset:\n\
                 \x20   type: file\n\
                 \x20   path: {}\n\
                 \x20   format: {}\n\
                 \x20 phases: [{{name: profiling, type: concurrency, requests: 2, concurrency: 1}}]\n",
                input.display(),
                case.format,
            ),
        )
        .expect("write config");

        let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
        assert!(
            output.status.success(),
            "{} must load from a Config-v2 file dataset: {}",
            case.format,
            diagnostic(&output)
        );
        let resolved = resolved_input(artifacts.path());
        assert_eq!(resolved["datasets"][0]["type"], "file", "{}", case.format);
        assert_eq!(
            resolved["datasets"][0]["format"], case.format,
            "{}",
            case.format
        );
    }
}

/// A Config-v2 file dataset has no authored options bag (the oracle's
/// `FileDataset` is `extra="forbid"`). The refusal must name the channel that
/// can carry the option — `--dataset-filter` — instead of the generic
/// "Public catalog format/source/options are catalog-owned" guidance, which
/// sends the reader to `type: public` for a format whose loader is
/// source-agnostic.
#[test]
fn config_file_options_bag_names_the_dataset_filter_channel() {
    let artifacts = tempfile::tempdir().unwrap();
    let fixtures = tempfile::tempdir().unwrap();
    let input = write_rows(fixtures.path(), &CASES[0]);
    let config = fixtures.path().join("file-options.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:9\"}}\n\
             \x20 tokenizer: {{name: builtin}}\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: hf_instruction_response\n\
             \x20   options: {{prompt_column: instruction}}\n\
             \x20 phases: [{{name: profiling, type: concurrency, requests: 2, concurrency: 1}}]\n",
            input.display(),
        ),
    )
    .expect("write config");

    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    let text = diagnostic(&output);
    assert!(!output.status.success(), "must fail closed: {text}");
    assert!(
        text.contains("--dataset-filter"),
        "the refusal must name the loader-option channel: {text}"
    );
    assert!(
        text.contains("--input-file"),
        "the remedy must name its route: {text}"
    );
    assert!(
        !text.contains("catalog-owned"),
        "the refusal must not claim catalog ownership for a source-agnostic format: {text}"
    );
}

/// A format the file route refuses `--dataset-filter` for must not be told to
/// use it: `fill_file_dataset` rejects that flag, so naming it would send the
/// reader to a remedy that cannot work.
#[test]
fn config_file_options_bag_names_no_flag_for_a_format_that_reads_no_options() {
    let artifacts = tempfile::tempdir().unwrap();
    let fixtures = tempfile::tempdir().unwrap();
    let input = fixtures.path().join("single_turn.jsonl");
    fs::write(&input, "{\"text\": \"Explain a four-stroke engine.\"}\n").expect("write fixture");
    let config = fixtures.path().join("file-options-single-turn.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: mock-model\n\
             \x20 endpoint: {{type: chat, url: \"http://127.0.0.1:9\"}}\n\
             \x20 tokenizer: {{name: builtin}}\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: single_turn\n\
             \x20   options: {{multi_turn: true}}\n\
             \x20 phases: [{{name: profiling, type: concurrency, requests: 2, concurrency: 1}}]\n",
            input.display(),
        ),
    )
    .expect("write config");

    let output = run_profile(artifacts.path(), &["--config", config.to_str().unwrap()]);
    let text = diagnostic(&output);
    assert!(!output.status.success(), "must fail closed: {text}");
    assert!(
        text.contains("no `options` bag"),
        "the refusal must name the options bag: {text}"
    );
    assert!(
        !text.contains("--dataset-filter"),
        "the file route refuses that flag for single_turn, so the refusal must name no flag: {text}"
    );
}

/// `spec_bench` reads the boolean `multi_turn` option, so the file route must
/// admit `--dataset-filter` for it and coerce the value to a JSON boolean.
/// A string value would otherwise fail the composer's `bool_option` type
/// check.
#[test]
fn spec_bench_multi_turn_filter_reaches_the_file_loader() {
    let artifacts = tempfile::tempdir().unwrap();
    let fixtures = tempfile::tempdir().unwrap();
    let input = write_rows(fixtures.path(), &CASES[2]);

    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "spec_bench",
            "--dataset-filter",
            "multi_turn=true",
        ],
    );
    assert!(
        output.status.success(),
        "spec_bench multi_turn must load from a local file: {}",
        diagnostic(&output)
    );
    // The composed sessions are the proof the filter reached the composer:
    // with `multi_turn` false each row would send only its first turn, and a
    // string value would fail `bool_option` before any session was built.
    let inputs: Value = serde_json::from_slice(
        &fs::read(artifacts.path().join("inputs.json")).expect("read inputs artifact"),
    )
    .expect("inputs artifact is JSON");
    let sessions = inputs["data"].as_array().expect("inputs sessions");
    assert_eq!(sessions.len(), 2, "{inputs}");
    for session in sessions {
        assert_eq!(
            session["payloads"].as_array().map(Vec::len),
            Some(2),
            "multi_turn=true must send both turns of every row: {session}"
        );
    }
}

/// A prompt long enough to exceed the default token budget
/// (`max_prompt_tokens` 1024, `max_total_tokens` 2048) and stay under the
/// raised one a `--dataset-filter` sets. Cycled from a small vocabulary so the
/// `builtin` (o200k) tokenizer yields roughly one token per word.
fn long_prompt() -> String {
    const VOCAB: &[&str] = &[
        "alpha",
        "bravo",
        "charlie",
        "delta",
        "echo",
        "foxtrot",
        "golf",
        "hotel",
        "india",
        "juliet",
        "kilo",
        "lima",
        "mike",
        "november",
        "oscar",
        "papa",
        "quebec",
        "romeo",
        "sierra",
        "tango",
        "uniform",
        "victor",
        "whiskey",
        "xray",
        "yankee",
        "zulu",
        "benchmark",
        "latency",
        "throughput",
        "tokenizer",
        "inference",
        "cluster",
        "measurement",
        "distribution",
        "percentile",
        "concurrency",
        "request",
        "response",
    ];
    (0..3000)
        .map(|index| VOCAB[index % VOCAB.len()])
        .collect::<Vec<_>>()
        .join(" ")
}

/// The sessions a dry run composed, read from its `inputs.json` artifact.
fn composed_sessions(artifact_dir: &Path) -> Value {
    serde_json::from_slice(
        &fs::read(artifact_dir.join("inputs.json")).expect("read inputs artifact"),
    )
    .expect("inputs artifact is JSON")
}

/// The turns of the single composed session.
fn composed_turns(artifact_dir: &Path) -> usize {
    let inputs = composed_sessions(artifact_dir);
    let sessions = inputs["data"].as_array().expect("inputs sessions");
    assert_eq!(sessions.len(), 1, "{inputs}");
    sessions[0]["payloads"]
        .as_array()
        .map(Vec::len)
        .unwrap_or(0)
}

#[test]
fn generic_hf_numeric_filters_keep_a_long_prompt_offline() {
    const REVISION: &str = "0123456789abcdef0123456789abcdef01234567";
    const DATASET: &str = "aiperf-fixture/filter-budget";
    const DATA_FILE: &str = "data/train-00000-of-00001.jsonl";
    let fixtures = tempfile::tempdir().unwrap();
    let hf_home = fixtures.path().join("hf");
    let cache = fixtures.path().join("dataset-cache");
    let repo = hf_home.join("hub/datasets--aiperf-fixture--filter-budget");
    let snapshot = repo.join("snapshots").join(REVISION);
    fs::create_dir_all(snapshot.join("data")).unwrap();
    fs::create_dir_all(repo.join("refs")).unwrap();
    fs::write(repo.join("refs").join(REVISION), REVISION).unwrap();
    fs::write(
        snapshot.join(DATA_FILE),
        format!(
            "{}\n",
            serde_json::json!({"prompt": long_prompt(), "completion": "done"})
        ),
    )
    .unwrap();
    let key = aiperf_workloads::dataset::huggingface::revision_cache_key(
        "https://huggingface.co",
        DATASET,
        REVISION,
    )
    .unwrap();
    aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(cache.clone())
        .seed_cache_entry(
            &key,
            &serde_json::to_vec(&serde_json::json!({
                "sha": REVISION,
                "siblings": [{"rfilename": DATA_FILE}],
            }))
            .unwrap(),
        )
        .unwrap();
    let base = [
        "--hf-dataset",
        DATASET,
        "--hf-revision",
        REVISION,
        "--hf-subset",
        "default",
        "--hf-split",
        "train",
    ];
    let hf_home = hf_home.to_string_lossy();
    let cache = cache.to_string_lossy();
    let environment = [
        ("HF_HOME", hf_home.as_ref()),
        ("HF_HUB_OFFLINE", "1"),
        ("AIPERF_DATASET_CACHE_DIR", cache.as_ref()),
    ];
    let control_artifacts = tempfile::tempdir().unwrap();
    let control = run_profile_env(control_artifacts.path(), &base, &environment);
    assert!(!control.status.success(), "{}", diagnostic(&control));
    // `--hf-dataset` defaults to the `hf` format, whose composer refuses an
    // all-filtered corpus itself (`HfAutoComposer`), so the scheduler's
    // "no sampleable conversations" is never reached: the registry propagates
    // this error with `?` before phase admission.
    assert!(
        diagnostic(&control).contains("no valid samples after processing HF dataset"),
        "{}",
        diagnostic(&control)
    );
    let mut raised = base.to_vec();
    raised.extend([
        "--dataset-filter",
        "max_prompt_tokens=8192",
        "--dataset-filter",
        "max_total_tokens=16384",
    ]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile_env(artifacts.path(), &raised, &environment);
    assert!(output.status.success(), "{}", diagnostic(&output));
    assert_eq!(composed_turns(artifacts.path()), 1);
}

#[test]
fn hf_output_len_filter_refuses_values_above_u32() {
    let fixtures = tempfile::tempdir().unwrap();
    let input = fixtures.path().join("rows.jsonl");
    fs::write(
        &input,
        "{\"text\":\"Explain how a four-stroke engine works.\"}\n",
    )
    .unwrap();
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(
        artifacts.path(),
        &[
            "--input-file",
            input.to_str().unwrap(),
            "--custom-dataset-type",
            "hf",
            "--dataset-filter",
            "output_len=4294967296",
        ],
    );
    assert!(!output.status.success(), "{}", diagnostic(&output));
    assert!(
        diagnostic(&output).contains("output_len"),
        "{}",
        diagnostic(&output)
    );
}

#[test]
fn conversation_filter_helpers_reject_invalid_numeric_and_boolean_text() {
    let fixtures = tempfile::tempdir().unwrap();
    let input = fixtures.path().join("rows.jsonl");
    fs::write(
        &input,
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain an engine.\"}]}\n",
    )
    .unwrap();
    for (filter, key) in [
        ("max_prompt_tokens=abc", "max_prompt_tokens"),
        ("multi_turn=yes", "multi_turn"),
    ] {
        let artifacts = tempfile::tempdir().unwrap();
        let output = run_profile(
            artifacts.path(),
            &[
                "--input-file",
                input.to_str().unwrap(),
                "--custom-dataset-type",
                "hf_conversation",
                "--dataset-filter",
                "conversation_column=messages",
                "--dataset-filter",
                filter,
            ],
        );
        assert!(!output.status.success(), "{}", diagnostic(&output));
        assert!(diagnostic(&output).contains(key), "{}", diagnostic(&output));
    }
}

/// A numeric loader option reaches the token budget through the file route's
/// only option channel, `--dataset-filter`.
///
/// `merge_dataset_filters` always merges a JSON string, so `usize_option` must
/// accept the decimal text or the documented `--dataset-filter
/// max_prompt_tokens=8192` example fails type validation before the budget is
/// consulted. The control run proves the value takes effect rather than merely
/// being accepted: `hf_conversation` applies the budget on its multi-turn arm
/// (the oracle's `HFConversationDatasetLoader` validates only there), so
/// without the filter the long row is outside the default 1024/2048 budget and
/// the phase has nothing to schedule.
#[test]
fn hf_conversation_numeric_dataset_filter_reaches_the_token_budget() {
    let fixtures = tempfile::tempdir().unwrap();
    let input = fixtures.path().join("conversation_long.jsonl");
    fs::write(
        &input,
        format!(
            "{{\"messages\": [{{\"role\": \"user\", \"content\": {}}}, \
             {{\"role\": \"assistant\", \"content\": \"Intake, compression, power, exhaust.\"}}]}}\n",
            serde_json::to_string(&long_prompt()).expect("encode prompt")
        ),
    )
    .expect("write fixture");

    let base = [
        "--input-file",
        input.to_str().unwrap(),
        "--custom-dataset-type",
        "hf_conversation",
        "--dataset-filter",
        "conversation_column=messages",
        "--dataset-filter",
        "multi_turn=true",
    ];

    let control_artifacts = tempfile::tempdir().unwrap();
    let control = run_profile(control_artifacts.path(), &base);
    assert!(
        !control.status.success(),
        "the default 1024/2048 budget must drop the long row: {}",
        diagnostic(&control)
    );
    assert!(
        diagnostic(&control).contains("no sampleable conversations"),
        "{}",
        diagnostic(&control)
    );

    let mut raised = base.to_vec();
    raised.extend([
        "--dataset-filter",
        "max_prompt_tokens=8192",
        "--dataset-filter",
        "max_total_tokens=16384",
    ]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &raised);
    assert!(
        output.status.success(),
        "the numeric filter must reach the token budget: {}",
        diagnostic(&output)
    );
    assert_eq!(
        composed_turns(artifacts.path()),
        1,
        "the raised budget must keep the long row"
    );
}

/// `sharegpt` reads the same token budget, so the file route must admit
/// `--dataset-filter` for it. Refusing it with "it reads no loader options"
/// would hide the budget entirely: a local ShareGPT corpus whose prompts
/// exceed 1024 tokens would lose every row with no way to raise the cap.
#[test]
fn sharegpt_numeric_dataset_filter_reaches_the_token_budget() {
    let fixtures = tempfile::tempdir().unwrap();
    let input = fixtures.path().join("sharegpt_long.jsonl");
    fs::write(
        &input,
        format!(
            "{{\"conversations\": [{{\"from\": \"human\", \"value\": {}}}, \
             {{\"from\": \"gpt\", \"value\": \"Intake, compression, power, exhaust.\"}}]}}\n",
            serde_json::to_string(&long_prompt()).expect("encode prompt")
        ),
    )
    .expect("write fixture");

    let base = [
        "--input-file",
        input.to_str().unwrap(),
        "--custom-dataset-type",
        "sharegpt",
    ];

    let control_artifacts = tempfile::tempdir().unwrap();
    let control = run_profile(control_artifacts.path(), &base);
    assert!(
        !control.status.success(),
        "the default 1024/2048 budget must drop the long row: {}",
        diagnostic(&control)
    );
    assert!(
        diagnostic(&control).contains("no sampleable conversations"),
        "{}",
        diagnostic(&control)
    );

    let mut raised = base.to_vec();
    raised.extend([
        "--dataset-filter",
        "max_prompt_tokens=8192",
        "--dataset-filter",
        "max_total_tokens=16384",
    ]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &raised);
    assert!(
        output.status.success(),
        "sharegpt must accept the numeric filter: {}",
        diagnostic(&output)
    );
    assert_eq!(
        composed_turns(artifacts.path()),
        1,
        "the raised budget must keep the long row"
    );
}

/// The boolean loader option `multi_turn` reaches the composer through the same
/// channel. `merge_dataset_filters` merges a JSON string, so `bool_option` must
/// accept `true`/`false` or a local conversation corpus cannot be benchmarked
/// multi-turn at all.
#[test]
fn hf_conversation_multi_turn_dataset_filter_reaches_the_composer() {
    let fixtures = tempfile::tempdir().unwrap();
    // One row holding two user/assistant pairs: multi-turn sends both turns,
    // while the default single-turn mode sends only the first user message.
    // A one-pair row cannot tell the two modes apart.
    let input = fixtures.path().join("conversation_two_pairs.jsonl");
    fs::write(
        &input,
        concat!(
            "{\"messages\": [",
            "{\"role\": \"user\", \"content\": \"Explain a four-stroke engine.\"}, ",
            "{\"role\": \"assistant\", \"content\": \"Intake, compression, power, exhaust.\"}, ",
            "{\"role\": \"user\", \"content\": \"What is a tokenizer?\"}, ",
            "{\"role\": \"assistant\", \"content\": \"It maps text to token ids.\"}]}\n",
        ),
    )
    .expect("write fixture");

    let base = [
        "--input-file",
        input.to_str().unwrap(),
        "--custom-dataset-type",
        "hf_conversation",
        "--dataset-filter",
        "conversation_column=messages",
    ];

    let control_artifacts = tempfile::tempdir().unwrap();
    let control = run_profile(control_artifacts.path(), &base);
    assert!(
        control.status.success(),
        "the fixture must load single-turn: {}",
        diagnostic(&control)
    );
    assert_eq!(
        composed_turns(control_artifacts.path()),
        1,
        "single-turn mode sends only the first user message"
    );

    let mut multi = base.to_vec();
    multi.extend(["--dataset-filter", "multi_turn=true"]);
    let artifacts = tempfile::tempdir().unwrap();
    let output = run_profile(artifacts.path(), &multi);
    assert!(
        output.status.success(),
        "multi_turn=true must be accepted for a file dataset: {}",
        diagnostic(&output)
    );
    assert_eq!(
        composed_turns(artifacts.path()),
        2,
        "multi_turn=true must send both pairs of the row"
    );
}
