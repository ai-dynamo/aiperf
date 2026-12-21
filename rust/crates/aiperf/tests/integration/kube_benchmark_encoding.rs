// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-level contract for the `kube profile` Config-v2 encoder
//! (kube encoding in the `aiperf` binary): benchmark flags, environment overlays,
//! and deployment flags over a `--config` document land in the rendered
//! AIPerfJob, and what cannot reproduce the compiled run is refused.

use std::fs;
use std::io::Write as _;
use std::process::{Command, Output};

/// Run the native binary with an empty PATH and no Python, plus the given
/// extra environment (the Config-v2 env overlay cases need `AIPERF_*` set
/// for the aiperf process itself).
fn aiperf(args: &[&str], env: &[(&str, &str)]) -> Output {
    let empty_path = tempfile::tempdir().expect("create empty PATH directory");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_remove("PYTHONPATH")
        .env_remove("AIPERF_PYTHON")
        .env("PATH", empty_path.path());
    crate::common::scrub_ambient_aiperf_env(&mut command);
    for (key, value) in env {
        command.env(key, value);
    }
    command.output().expect("run native aiperf binary")
}

/// The encoded-path invocation: `--manifest-dry-run --operator` renders the
/// would-be CR without a cluster.
fn encode_args<'a>(config: &'a str, extra: &[&'a str]) -> Vec<&'a str> {
    let mut args = vec![
        "kube",
        "profile",
        "--manifest-dry-run",
        "--operator",
        "--name",
        "encode-preview",
        "--config",
        config,
        "--image",
        "registry.example/aiperf:latest",
        "-n",
        "bench-ns",
    ];
    args.extend_from_slice(extra);
    args
}

fn rendered_cr(output: &Output) -> serde_json::Value {
    assert_eq!(
        output.status.code(),
        Some(0),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    // The `profile --manifest-dry-run` preview emits the oracle's
    // two-space-indented JSON; `generate` emits the oracle's YAML spelling
    // (ruamel `yaml.dump`). YAML 1.2 parses both, so this helper stays
    // leaf-agnostic; leaf-specific format pins live at the generate call
    // sites.
    let document: serde_json::Value =
        serde_yaml::from_slice(&output.stdout).expect("native dry-run CR (JSON or YAML)");
    // Every encoded CR carries only keys the AIPerfJob CRD advertises: the
    // apiserver prunes the rest at admission, and the reproduction check
    // (which decodes both spellings) cannot see the loss.
    let benchmark = &document["spec"]["benchmark"];
    assert_advertised_keys(&job_crd_benchmark_schema(), benchmark, "benchmark");
    document
}

fn write_config(directory: &tempfile::TempDir, name: &str, content: &str) -> String {
    let path = directory.path().join(name);
    fs::write(&path, content).expect("write Config-v2 fixture");
    path.to_string_lossy().into_owned()
}

#[test]
fn suite_cli_projection_carries_the_implicit_full_pass() {
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--name",
            "full-pass-preview",
            "--model",
            "m",
            "--url",
            "http://127.0.0.1:9",
            "--public-dataset",
            "spec_al_mtbench",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ],
        &[],
    );
    let document = rendered_cr(&output);
    let phases = &document["spec"]["benchmark"]["phases"];
    let phase = phases
        .as_array()
        .and_then(|phases| phases.iter().find(|phase| phase["name"] == "profiling"))
        .unwrap_or(phases);
    assert_eq!(phase["sessions"], "all");
    assert!(phase["requests"].is_null());
}

/// Record pairs that differ only in their two nonnegative graph block identifiers.
pub(super) const DOMAIN_RECORD_PAIRS: [[&str; 2]; 3] = [
    ["41", "42"],
    ["9223372036854775808", "9223372036854775809"],
    ["18446744073709551616", "18446744073709551617"],
];

pub(super) fn domain_inline_config(ids: [&str; 2]) -> String {
    let [first, second] = ids;
    // Root tool/system token counts are optional validation-only metadata in
    // the WEKA parser, not fields retained in WekaTrace. Omit them at authoring
    // rather than repairing numeric values redacted by public preview output.
    let records = format!(
        r#"[{{"id":"root","models":["m"],"block_size":64,"hash_id_scope":"global","requests":[{{"t":0.0,"type":"n","model":"m","in":128,"out":8,"hash_ids":[{first},{second}],"input_types":["text"],"output_types":["text"],"stop":"end","api_time":0.05,"think_time":0.0}}]}}]"#
    );
    format!(
        "schemaVersion: \"2.0\"\nrandomSeed: 42\nbenchmark:\n  model: m\n  replayEngine: graph\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: http://127.0.0.1:9, type: chat, streaming: true}}\n  dataset:\n    type: file\n    format: weka_trace\n    sampling: sequential\n    options: {{}}\n    records: {records}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n  runtime: {{workers: 1, ui: none}}\n"
    )
}

/// Descend without ever decoding a number through `Value` or f64.
pub(super) fn domain_raw_at(json: &str, path: &[&str]) -> String {
    let mut raw = json.to_owned();
    for key in path {
        raw = if raw.trim_start().starts_with('[') {
            let values: Vec<Box<serde_json::value::RawValue>> =
                serde_json::from_str(&raw).expect("raw array");
            values[key.parse::<usize>().expect("array index")]
                .get()
                .to_owned()
        } else {
            let values: std::collections::BTreeMap<String, Box<serde_json::value::RawValue>> =
                serde_json::from_str(&raw).expect("raw object");
            values[*key].get().to_owned()
        };
    }
    raw
}

pub(super) fn domain_authored_records(document: &str) -> String {
    // `kube generate` renders the oracle's YAML spelling while the profile
    // preview renders JSON. Normalize YAML to JSON text for the raw descent;
    // the wide numeric witnesses ride inside the inline-records carrier's
    // json STRING, so no numeric text crosses a decoding boundary here.
    let normalized;
    let document = if serde_json::from_str::<serde_json::Value>(document).is_ok() {
        document
    } else {
        let value: serde_json::Value =
            serde_yaml::from_str(document).expect("public CR is YAML when not JSON");
        normalized = serde_json::to_string(&value).expect("re-encode CR as JSON");
        &normalized
    };
    let spec = domain_raw_at(document, &["spec"]);
    let fields: std::collections::BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(&spec).unwrap();
    if let Some(raw) = fields.get("inlineRecords") {
        let carrier: aiperf_core::kubernetes_contracts::inline_records::InlineRecords =
            serde_json::from_str(raw.get()).unwrap();
        let benchmark: serde_json::Value = serde_json::from_str(fields["benchmark"].get()).unwrap();
        carrier.validate_benchmark(&benchmark).unwrap();
        return carrier.entry().json().to_owned();
    }
    let benchmark = domain_raw_at(document, &["spec", "benchmark"]);
    let fields: std::collections::BTreeMap<String, Box<serde_json::value::RawValue>> =
        serde_json::from_str(&benchmark).expect("authored benchmark");
    assert_ne!(
        fields.contains_key("dataset"),
        fields.contains_key("datasets"),
        "exactly one dataset owner"
    );
    if fields.contains_key("dataset") {
        domain_raw_at(&benchmark, &["dataset", "records"])
    } else {
        domain_raw_at(&benchmark, &["datasets", "0", "records"])
    }
}

pub(super) fn domain_assert_records(records: &str, ids: [&str; 2]) {
    let rows: Vec<Box<serde_json::value::RawValue>> =
        serde_json::from_str(records).expect("records retain array topology");
    assert_eq!(rows.len(), 1, "one inline conversation");
    assert_eq!(domain_raw_at(records, &["0", "id"]), r#""root""#);
    let hashes = domain_raw_at(records, &["0", "requests", "0", "hash_ids"]);
    let hashes: Vec<Box<serde_json::value::RawValue>> =
        serde_json::from_str(&hashes).expect("raw block ids");
    assert_eq!(hashes.len(), 2);
    assert_eq!(hashes[0].get(), ids[0], "first exact numeric token");
    assert_eq!(hashes[1].get(), ids[1], "adjacent exact numeric token");
}

/// Persist raw process evidence before any status/JSON assertion. The promoted
/// capability selector keeps its directory on failure; callers can select a new durable
/// parent-owned evidence root with AIPERF_BASELINE_EVIDENCE_DIR.
pub(super) fn domain_observe(directory: &std::path::Path, label: &str, output: &Output) {
    let root = std::env::var_os("AIPERF_BASELINE_EVIDENCE_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| directory.join("evidence"));
    fs::create_dir_all(&root).expect("create W3 evidence directory");
    let status = format!("{:?}\n", output.status);
    for (suffix, bytes) in [
        ("stdout", output.stdout.as_slice()),
        ("stderr", output.stderr.as_slice()),
        ("status", status.as_bytes()),
    ] {
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(root.join(format!("{label}.{suffix}")))
            .expect("retain new evidence without overwriting earlier RED");
        file.write_all(bytes).expect("write raw process evidence");
    }
    eprintln!(
        "W3 {label}: {:?}; raw evidence: {}",
        output.status,
        root.display()
    );
}

/// Local native validation plus full materialization are prerequisites, not a
/// claim that a graph workload executed or Kubernetes admitted a resource.
pub(super) fn domain_local_records(
    directory: &std::path::Path,
    label: &str,
    config: &str,
    ids: [&str; 2],
) -> String {
    let validated = aiperf(&["config", "validate", config], &[]);
    domain_observe(directory, &format!("{label}-validate"), &validated);
    assert_eq!(
        validated.status.code(),
        Some(0),
        "local fixture: {validated:?}"
    );
    assert!(String::from_utf8_lossy(&validated.stdout).contains("Configuration valid:"));
    let materialized = aiperf(
        &["config", "expand", config, "--full", "--format", "json"],
        &[],
    );
    domain_observe(directory, &format!("{label}-expand"), &materialized);
    assert_eq!(
        materialized.status.code(),
        Some(0),
        "local materialization: {materialized:?}"
    );
    let text = std::str::from_utf8(&materialized.stdout).expect("native JSON UTF-8");
    let benchmark = domain_raw_at(text, &["variations", "0", "benchmark"]);
    assert_eq!(domain_raw_at(&benchmark, &["replay_engine"]), r#""graph""#);
    let records = domain_raw_at(&benchmark, &["datasets", "0", "records"]);
    domain_assert_records(&records, ids);
    records
}

const BASE_CONFIG: &str = r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#;

#[test]
fn cli_lengths_complete_a_prompts_less_config_in_the_emitted_kube_document() {
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(
        &directory,
        "no-prompts.yaml",
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {name: builtin}\n  endpoint: {type: chat, url: http://127.0.0.1:9, streaming: true}\n  dataset: {type: synthetic, entries: 5}\n  phases: {type: concurrency, concurrency: 1, requests: 2}\n",
    );
    for (extra, expected_model) in [
        (vec!["--isl", "128", "--osl", "32"], "mock-model"),
        (
            vec!["--isl", "128", "--osl", "32", "--model", "replacement"],
            "replacement",
        ),
    ] {
        let output = aiperf(&encode_args(&config, &extra), &[]);
        // The document-only baseline compiles with text disabled; CLI lengths
        // enable text while the encoded document keeps exactly one model owner.
        let document = rendered_cr(&output);
        let benchmark = &document["spec"]["benchmark"];
        if expected_model == "mock-model" {
            // The untouched document keeps its scalar model shorthand.
            assert_eq!(benchmark["model"], expected_model, "{benchmark}");
            assert!(benchmark.get("models").is_none(), "{benchmark}");
        } else {
            // A CLI model override replaces the shorthand with canonical models.
            assert!(benchmark.get("model").is_none(), "{benchmark}");
            let models = benchmark["models"]["items"]
                .as_array()
                .expect("model items");
            assert_eq!(models.len(), 1);
            assert_eq!(models[0]["name"], expected_model);
        }
        let dataset = if benchmark["dataset"].is_null() {
            &benchmark["datasets"][0]
        } else {
            &benchmark["dataset"]
        };
        assert_eq!(dataset["prompts"]["isl"]["mean"], 128.0);
        assert_eq!(dataset["prompts"]["osl"]["mean"], 32.0);
    }
}

/// Distributed control for the sequence-distribution text gate: a `sequenceDistribution`
/// supplies lengths but never enables text, so an absent `prompts.isl`
/// expands locally to the fixed zero and the Kubernetes document carries no
/// fabricated ISL for the remote materialization to inherit, while an
/// explicit ISL (the shipped long_context shape) survives both.
#[test]
fn sequence_distribution_text_gate_matches_locally_and_in_the_kube_document() {
    let directory = tempfile::tempdir().unwrap();
    for (name, isl_line, expected_local_isl, expected_cr_isl) in [
        ("no isl", "", 0.0, None),
        ("explicit isl", "      isl: 550\n", 550.0, Some(550.0)),
    ] {
        let config = write_config(
            &directory,
            "sequence-distribution.yaml",
            &format!(
                "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  tokenizer: {{name: builtin}}\n  endpoint: {{type: chat, url: http://127.0.0.1:9, streaming: true}}\n  dataset:\n    type: synthetic\n    entries: 5\n    prompts:\n{isl_line}      sequenceDistribution:\n        - {{isl: 64, osl: 8, probability: 100}}\n    images: {{batchSize: 1, width: 4, height: 3}}\n  phases: {{type: concurrency, concurrency: 1, requests: 2}}\n"
            ),
        );
        let expanded = aiperf(
            &["config", "expand", &config, "--full", "--format", "json"],
            &[],
        );
        assert_eq!(
            expanded.status.code(),
            Some(0),
            "{name}: {}",
            String::from_utf8_lossy(&expanded.stderr)
        );
        let expanded: serde_json::Value =
            serde_json::from_slice(&expanded.stdout).expect("expanded JSON");
        let prompts = &expanded["variations"][0]["benchmark"]["datasets"][0]["prompts"];
        assert_eq!(
            prompts["isl"]["value"].as_f64(),
            Some(expected_local_isl),
            "{name}: {prompts}"
        );
        assert_eq!(
            prompts["sequence_distribution"].as_array().map(Vec::len),
            Some(1),
            "{name}: {prompts}"
        );

        let document = rendered_cr(&aiperf(&encode_args(&config, &[]), &[]));
        let benchmark = &document["spec"]["benchmark"];
        let dataset = if benchmark["dataset"].is_null() {
            &benchmark["datasets"][0]
        } else {
            &benchmark["dataset"]
        };
        let isl = &dataset["prompts"]["isl"];
        match expected_cr_isl {
            None => assert!(isl.is_null(), "{name}: fabricated ISL {dataset}"),
            Some(expected) => {
                assert_eq!(
                    isl.as_f64().or_else(|| isl["value"].as_f64()),
                    Some(expected),
                    "{name}: {dataset}"
                )
            }
        }
        assert!(
            !dataset["prompts"]["sequenceDistribution"].is_null()
                || !dataset["prompts"]["sequence_distribution"].is_null(),
            "{name}: {dataset}"
        );
    }
}

/// A document with explicit prompts must also lose its old shorthand when the
/// encoded invocation overrides the model, just as a text-disabled baseline does.
#[test]
fn cli_model_override_replaces_shorthand_with_a_valid_document_baseline() {
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(&directory, "model.yaml", BASE_CONFIG);
    let output = aiperf(
        &encode_args(&config, &["--concurrency", "4", "--model", "replacement"]),
        &[],
    );
    let document = rendered_cr(&output);
    let benchmark = &document["spec"]["benchmark"];
    assert!(benchmark.get("model").is_none(), "{benchmark}");
    let models = benchmark["models"]["items"]
        .as_array()
        .expect("canonical models");
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["name"], "replacement");
}

/// A strategy-only CLI override still needs every model item from the valid
/// document baseline, whether it used singular shorthand or a models list.
#[test]
fn cli_strategy_only_override_preserves_document_model_items() {
    let directory = tempfile::tempdir().unwrap();
    for (declaration, expected_names) in [
        ("model: nvidia/Llama-4", vec!["nvidia/Llama-4"]),
        ("models: [a, b]", vec!["a", "b"]),
    ] {
        let source = BASE_CONFIG.replace("model: nvidia/Llama-4", declaration);
        let config = write_config(&directory, "strategy.yaml", &source);
        let output = aiperf(
            &encode_args(&config, &["--model-selection-strategy", "random"]),
            &[],
        );
        let document = rendered_cr(&output);
        let benchmark = &document["spec"]["benchmark"];
        assert!(benchmark.get("model").is_none(), "{benchmark}");
        assert_eq!(benchmark["models"]["strategy"], "random");
        let names: Vec<_> = benchmark["models"]["items"]
            .as_array()
            .expect("model items")
            .iter()
            .map(|item| item["name"].as_str().expect("model name"))
            .collect();
        assert_eq!(names, expected_names);
    }
}

/// A public single-file dataset authored only by CLI flags reaches both
/// Kubernetes previews: the operator CR carries the catalog name plus
/// `hf_subset` (no partial `source`), and the direct path renders too. A
/// successful preview has already passed the reproduction gate.
#[test]
fn cli_public_hub_file_subset_reaches_the_emitted_kube_document() {
    for operator in ["--operator", "--operator=false"] {
        let state = tempfile::tempdir().expect("create kube state directory");
        let state_path = state.path().join("last_kube_benchmark.json");
        let args = [
            "kube",
            "profile",
            "--manifest-dry-run",
            operator,
            "--name",
            "agentperf-preview",
            "--model",
            "test/model",
            "--url",
            "http://endpoint.invalid:8000",
            "--public-dataset",
            "agentperf_v2",
            "--hf-subset",
            "glm-5.3-flash/public",
            "--scenario",
            "agentperf-v2",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ];
        let state_env = state_path.to_str().expect("state path is UTF-8");
        let output = aiperf(&args, &[("AIPERF_LAST_KUBE_BENCHMARK_PATH", state_env)]);
        if operator == "--operator" {
            let document = rendered_cr(&output);
            let dataset = &document["spec"]["benchmark"]["datasets"][0];
            assert_eq!(dataset["type"], "public", "{dataset}");
            assert_eq!(dataset["name"], "agentperf_v2", "{dataset}");
            assert_eq!(dataset["hf_subset"], "glm-5.3-flash/public", "{dataset}");
            assert!(dataset.get("source").is_none(), "{dataset}");
        } else {
            assert_eq!(
                output.status.code(),
                Some(0),
                "{operator}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                String::from_utf8_lossy(&output.stdout).contains("glm-5.3-flash/public"),
                "{operator}: the direct preview names the subset"
            );
        }
    }
}

const DOMAIN_POOL_PRIVATE_KEY: &str = "private-map-canary";

fn domain_pool_privacy_source(empty: bool) -> String {
    let mut pools = serde_json::Map::new();
    pools.insert(
        DOMAIN_POOL_PRIVATE_KEY.to_owned(),
        if empty {
            serde_json::json!([])
        } else {
            serde_json::json!([{"type":"random_pool", "text":"hello from a valid named pool"}])
        },
    );
    format!(
        "schemaVersion: '2.0'\nrandomSeed: 42\nbenchmark:\n  model: m\n  tokenizer: {{name: builtin}}\n  endpoint: {{url: 'http://127.0.0.1:9', type: chat, streaming: true}}\n  dataset: {{type: file, format: random_pool, sampling: sequential, options: {{}}, records: {}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n  runtime: {{workers: 1, ui: none}}\n",
        serde_json::Value::Object(pools),
    )
}

fn domain_pool_privacy_args<'a>(
    config: &'a str,
    leaf: &'a str,
    direct: bool,
    encoded: bool,
) -> Vec<&'a str> {
    let mut args = encode_args(config, &[]);
    args[1] = leaf;
    if leaf == "generate" {
        args.retain(|arg| *arg != "--manifest-dry-run");
    }
    if direct {
        *args.iter_mut().find(|arg| **arg == "--operator").unwrap() = "--no-operator";
    }
    if encoded {
        args.extend(["--concurrency", "2"]);
    }
    args
}

fn domain_pool_privacy_process(args: &[&str], warn: bool) -> Output {
    let empty_path = tempfile::tempdir().unwrap();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_clear()
        .env("PATH", empty_path.path());
    if warn {
        // This is the actual tracing directive, not a Config-v2 overlay.
        command.env("AIPERF_LOG", "warn");
    }
    command.output().unwrap()
}

/// Paired valid public preview and trusted local canonical failure establish
/// that an empty pool is the only changed input. The local diagnostic is
/// intentionally rich; privacy assertions cover only Kubernetes output.
fn domain_pool_privacy_refusal(leaf: &str, direct: bool, encoded: bool) {
    let directory = tempfile::tempdir().unwrap();
    let positive = write_config(
        &directory,
        "pool-positive.yaml",
        &domain_pool_privacy_source(false),
    );
    let negative = write_config(
        &directory,
        "pool-empty.yaml",
        &domain_pool_privacy_source(true),
    );
    let mut leaks = Vec::new();
    for warn in [false, true] {
        let label = format!(
            "w3-pool-privacy-{leaf}-{}-{}-{}",
            if direct { "direct" } else { "operator" },
            if encoded { "encoded" } else { "config-only" },
            if warn { "warn" } else { "default" }
        );
        let valid = domain_pool_privacy_process(
            &domain_pool_privacy_args(&positive, leaf, direct, encoded),
            warn,
        );
        domain_observe(directory.path(), &format!("{label}-positive"), &valid);
        assert_eq!(
            valid.status.code(),
            Some(0),
            "otherwise-valid same-family public control failed: {valid:?}"
        );
        assert!(
            String::from_utf8_lossy(&valid.stdout).contains(DOMAIN_POOL_PRIVATE_KEY),
            "valid operational publication must retain source records"
        );
        if !direct {
            // The operator preview is the would-be CR. `tokenizer` is a CRD
            // `type: object` whose name contains the `token` fragment, so
            // key-name redaction must not rewrite it: the preview stays
            // apply-able and keeps the authored tokenizer choice.
            let document: serde_json::Value =
                serde_yaml::from_slice(&valid.stdout).expect("rendered operator CR");
            assert_eq!(
                document["spec"]["benchmark"]["tokenizer"]["name"], "builtin",
                "{label}: the tokenizer object must survive redaction"
            );
        }

        let canonical = domain_pool_privacy_process(&["config", "validate", &negative], warn);
        domain_observe(
            directory.path(),
            &format!("{label}-local-empty-cause"),
            &canonical,
        );
        assert_eq!(
            canonical.status.code(),
            Some(1),
            "semantic canonical failure, not argv refusal: {canonical:?}"
        );
        let canonical_text = format!(
            "{}{}",
            String::from_utf8_lossy(&canonical.stdout),
            String::from_utf8_lossy(&canonical.stderr)
        );
        assert!(
            canonical_text.contains("dataset.records pool"),
            "{canonical_text}"
        );
        assert!(
            canonical_text.contains("is empty; every pool must contain at least one record"),
            "{canonical_text}"
        );
        assert!(
            canonical_text.contains(DOMAIN_POOL_PRIVATE_KEY),
            "trusted local control must locate the exact authored pool"
        );

        let refused = domain_pool_privacy_process(
            &domain_pool_privacy_args(&negative, leaf, direct, encoded),
            warn,
        );
        domain_observe(directory.path(), &format!("{label}-public-empty"), &refused);
        assert_eq!(
            refused.status.code(),
            Some(1),
            "same-family content failure must reach canonical admission: {refused:?}"
        );
        for (channel, bytes) in [("stdout", &refused.stdout), ("stderr", &refused.stderr)] {
            if String::from_utf8_lossy(bytes).contains(DOMAIN_POOL_PRIVATE_KEY) {
                leaks.push(format!("{label}/{channel}"));
            }
        }
    }
    assert!(
        leaks.is_empty(),
        "carrier-derived map key leaked after canonical empty-pool refusal in {leaks:?}; inspect retained raw default/WARN process evidence"
    );
}

#[test]
fn domain_pool_privacy_profile_operator_config_only() {
    domain_pool_privacy_refusal("profile", false, false);
}
#[test]
fn domain_pool_privacy_generate_operator_config_only() {
    domain_pool_privacy_refusal("generate", false, false);
}
#[test]
fn domain_pool_privacy_profile_operator_encoded() {
    domain_pool_privacy_refusal("profile", false, true);
}
#[test]
fn domain_pool_privacy_generate_operator_encoded() {
    domain_pool_privacy_refusal("generate", false, true);
}
#[test]
fn domain_pool_privacy_profile_direct_config_only() {
    domain_pool_privacy_refusal("profile", true, false);
}
#[test]
fn domain_pool_privacy_generate_direct_config_only() {
    domain_pool_privacy_refusal("generate", true, false);
}
#[test]
fn domain_pool_privacy_profile_direct_encoded() {
    domain_pool_privacy_refusal("profile", true, true);
}
#[test]
fn domain_pool_privacy_generate_direct_encoded() {
    domain_pool_privacy_refusal("generate", true, true);
}

/// The encoded Kubernetes leaves compile filtered in-memory authoring for a
/// bare Config-v2 document exactly as for an AIPerfJob. `kube_job_manifest_value`
/// detaches the file dataset's inline records into the envelope carrier, and
/// `config_v2_authoring_from_kube_spec` excludes that carrier, so the encoded
/// path must restore it for both input shapes. This fixture is a bare document
/// whose only dataset source is inline records; reverting the bare-arm carrier
/// extraction refuses it with a file dataset that has neither path nor records.
#[test]
fn encoded_bare_config_restores_detached_inline_records() {
    let directory = tempfile::tempdir().expect("bare inline records fixture");
    let source = concat!(
        "schemaVersion: '2.0'\n",
        "benchmark:\n",
        "  model: mock-model\n",
        "  endpoint: {url: 'http://127.0.0.1:9', type: chat}\n",
        "  dataset: {type: file, format: single_turn, records: [{text: 'bare-inline-record-canary'}]}\n",
        "  phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    );
    let path = write_config(&directory, "bare-inline-records.yaml", source);
    for leaf in ["profile", "generate"] {
        for direct in [false, true] {
            let mut args = encode_args(&path, &["--concurrency", "2"]);
            args[1] = leaf;
            if leaf == "generate" {
                args.retain(|arg| *arg != "--manifest-dry-run");
            }
            if direct {
                *args.iter_mut().find(|arg| **arg == "--operator").unwrap() = "--no-operator";
            }
            let output = aiperf(&args, &[]);
            assert_eq!(
                output.status.code(),
                Some(0),
                "{leaf}/direct={direct}: {output:?}"
            );
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(
                text.contains("bare-inline-record-canary"),
                "{leaf}/direct={direct}: the detached inline records must reach the encoded publication: {text}"
            );
        }
    }
}

#[test]
fn domain_noncarrier_pool_privacy_neighbor_keeps_existing_field_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let source = BASE_CONFIG.replace(
        "endpoint: {url: http://llm.example.test:8000}",
        "endpoint: {url: http://llm.example.test:8000, timeout: ordinary-noncarrier-diagnostic-canary}",
    );
    let path = write_config(&directory, "noncarrier-invalid-timeout.yaml", &source);
    for leaf in ["profile", "generate"] {
        for direct in [false, true] {
            for encoded in [false, true] {
                for warn in [false, true] {
                    let output = domain_pool_privacy_process(
                        &domain_pool_privacy_args(&path, leaf, direct, encoded),
                        warn,
                    );
                    let label =
                        format!("w3-noncarrier-diagnostic-{leaf}-{direct}-{encoded}-{warn}");
                    domain_observe(directory.path(), &label, &output);
                    assert_eq!(output.status.code(), Some(1), "{output:?}");
                    let text = format!(
                        "{}{}",
                        String::from_utf8_lossy(&output.stdout),
                        String::from_utf8_lossy(&output.stderr)
                    );
                    assert!(text.contains("timeout"), "{text}");
                    assert!(
                        text.contains("ordinary-noncarrier-diagnostic-canary"),
                        "noncarrier errors retain their established authored-value detail: {text}"
                    );
                }
            }
        }
    }
}

fn domain_revision_process(directory: &std::path::Path, args: &[&str], warn: bool) -> Output {
    let empty_path = tempfile::tempdir().unwrap();
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(args)
        .env_clear()
        .env("PATH", empty_path.path())
        .env("HOME", directory)
        .env("KUBECONFIG", directory.join("unusable-kubeconfig"));
    if warn {
        command.env("AIPERF_LOG", "warn");
    }
    command.output().unwrap()
}

fn domain_revision_record(
    directory: &std::path::Path,
    label: &str,
    args: &[&str],
    warn: bool,
) -> Output {
    let output = domain_revision_process(directory, args, warn);
    domain_observe(directory, label, &output);
    output
}

fn domain_revision_text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn domain_revision_empty_pool_guard(
    directory: &std::path::Path,
    label: &str,
    path: &str,
    warn: bool,
) {
    let output = domain_revision_record(directory, label, &["config", "validate", path], warn);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let text = domain_revision_text(&output);
    assert!(text.contains("dataset.records pool"), "{text}");
    assert!(
        text.contains("is empty; every pool must contain at least one record"),
        "{text}"
    );
    assert!(
        text.contains(DOMAIN_POOL_PRIVATE_KEY),
        "trusted local diagnostics remain rich: {text}"
    );
}

fn domain_revision_leaks(label: &str, output: &Output, canary: &str, failures: &mut Vec<String>) {
    for (channel, bytes) in [("stdout", &output.stdout), ("stderr", &output.stderr)] {
        if String::from_utf8_lossy(bytes).contains(canary) {
            failures.push(format!("{label}/{channel}: {canary}"));
        }
    }
}

#[test]
fn domain_revision_preflight_inline_error_privacy_is_local_before_contact() {
    let directory = tempfile::tempdir().unwrap();
    let positive = write_config(
        &directory,
        "preflight-valid.yaml",
        &domain_pool_privacy_source(false),
    );
    let negative = write_config(
        &directory,
        "preflight-empty.yaml",
        &domain_pool_privacy_source(true),
    );
    let mut leaks = Vec::new();
    for mode in ["operator", "direct"] {
        for warn in [false, true] {
            let label = format!("w3-revision-preflight-{mode}-{warn}");
            // This is an honest local positive, NOT a claim that preflight
            // succeeds without a cluster. No valid preflight is executed.
            let valid = domain_revision_record(
                directory.path(),
                &format!("{label}-local-valid"),
                &["config", "validate", &positive],
                warn,
            );
            assert_eq!(valid.status.code(), Some(0), "{valid:?}");
            domain_revision_empty_pool_guard(
                directory.path(),
                &format!("{label}-local-empty"),
                &negative,
                warn,
            );
            let output = domain_revision_record(
                directory.path(),
                &format!("{label}-public-empty"),
                &[
                    "kube",
                    "preflight",
                    "--namespace",
                    "bench",
                    "--config",
                    &negative,
                    "--mode",
                    mode,
                    "--output",
                    "json",
                ],
                warn,
            );
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(
                output.stdout.is_empty(),
                "local input refusal must precede a connectivity report: {output:?}"
            );
            domain_revision_leaks(&label, &output, DOMAIN_POOL_PRIVATE_KEY, &mut leaks);
        }
    }
    assert!(
        leaks.is_empty(),
        "public preflight disclosed inline source before contact: {leaks:?}"
    );
}

#[test]
fn domain_revision_bare_kube_validate_inline_error_privacy_preserves_valid_controls() {
    let directory = tempfile::tempdir().unwrap();
    let positive = write_config(
        &directory,
        "kube-validate-valid.yaml",
        &domain_pool_privacy_source(false),
    );
    let negative = write_config(
        &directory,
        "kube-validate-empty.yaml",
        &domain_pool_privacy_source(true),
    );
    let mut leaks = Vec::new();
    for strict in [false, true] {
        for warn in [false, true] {
            let label = format!("w3-revision-bare-validate-{strict}-{warn}");
            let mut args = vec![
                "kube",
                "validate",
                "--files",
                positive.as_str(),
                "--output",
                "json",
            ];
            if strict {
                args.push("--strict");
            }
            let valid =
                domain_revision_record(directory.path(), &format!("{label}-valid"), &args, warn);
            assert_eq!(valid.status.code(), Some(0), "{valid:?}");
            let report: serde_json::Value = serde_json::from_slice(&valid.stdout).unwrap();
            assert_eq!(report[0]["passed"], true);
            assert!(
                report[0]["warnings"]
                    .to_string()
                    .contains("bare AIPerf config"),
                "the bare-config warning marks the path taken: {:?}",
                report[0]["warnings"]
            );
            domain_revision_leaks(
                &format!("{label}-valid-report"),
                &valid,
                DOMAIN_POOL_PRIVATE_KEY,
                &mut leaks,
            );
            domain_revision_empty_pool_guard(
                directory.path(),
                &format!("{label}-local-empty"),
                &negative,
                warn,
            );
            args[3] = &negative;
            let output = domain_revision_record(
                directory.path(),
                &format!("{label}-public-empty"),
                &args,
                warn,
            );
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(report[0]["passed"], false);
            assert!(!report[0]["errors"].as_array().unwrap().is_empty());
            domain_revision_leaks(&label, &output, DOMAIN_POOL_PRIVATE_KEY, &mut leaks);
        }
    }
    assert!(
        leaks.is_empty(),
        "public bare kube validator disclosed inline source: {leaks:?}"
    );
}

const DOMAIN_NORMALIZATION_PRIVATE_KEY: &str = "normalization-private-canary";

fn domain_revision_normalization_source(base: &str) -> String {
    format!("variables: {{{DOMAIN_NORMALIZATION_PRIVATE_KEY}: 18446744073709551616}}\n{base}")
}

fn domain_revision_normalization_guard(
    directory: &std::path::Path,
    label: &str,
    path: &str,
    warn: bool,
) {
    let output = domain_revision_record(directory, label, &["config", "validate", path], warn);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let text = domain_revision_text(&output);
    assert!(
        text.contains("exceeds the 64-bit JSON value domain"),
        "{text}"
    );
    assert!(
        text.contains("variables.normalization-private-canary"),
        "local normalization must identify the exact authored key: {text}"
    );
}

fn domain_revision_normalization_refusal(leaf: &str, direct: bool, encoded: bool) {
    let directory = tempfile::tempdir().unwrap();
    let source = domain_pool_privacy_source(false);
    let positive = write_config(&directory, "normalization-valid.yaml", &source);
    let negative = write_config(
        &directory,
        "normalization-wide-variable.yaml",
        &domain_revision_normalization_source(&source),
    );
    let mut leaks = Vec::new();
    for warn in [false, true] {
        let label = format!("w3-revision-normalization-{leaf}-{direct}-{encoded}-{warn}");
        let valid = domain_revision_record(
            directory.path(),
            &format!("{label}-valid"),
            &domain_pool_privacy_args(&positive, leaf, direct, encoded),
            warn,
        );
        assert_eq!(
            valid.status.code(),
            Some(0),
            "valid same-family preview failed: {valid:?}"
        );
        assert!(String::from_utf8_lossy(&valid.stdout).contains(DOMAIN_POOL_PRIVATE_KEY));
        domain_revision_normalization_guard(
            directory.path(),
            &format!("{label}-local-wide"),
            &negative,
            warn,
        );
        let output = domain_revision_record(
            directory.path(),
            &format!("{label}-public-wide"),
            &domain_pool_privacy_args(&negative, leaf, direct, encoded),
            warn,
        );
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(
            output.stdout.is_empty(),
            "invalid source must not publish a partial manifest: {output:?}"
        );
        domain_revision_leaks(
            &label,
            &output,
            DOMAIN_NORMALIZATION_PRIVATE_KEY,
            &mut leaks,
        );
        domain_revision_leaks(&label, &output, DOMAIN_POOL_PRIVATE_KEY, &mut leaks);
    }
    assert!(
        leaks.is_empty(),
        "pre-normalization Kubernetes source key disclosure: {leaks:?}"
    );
}

#[test]
fn domain_revision_normalization_profile_operator_config_only() {
    domain_revision_normalization_refusal("profile", false, false);
}
#[test]
fn domain_revision_normalization_generate_operator_config_only() {
    domain_revision_normalization_refusal("generate", false, false);
}
#[test]
fn domain_revision_normalization_profile_operator_encoded() {
    domain_revision_normalization_refusal("profile", false, true);
}
#[test]
fn domain_revision_normalization_generate_operator_encoded() {
    domain_revision_normalization_refusal("generate", false, true);
}
#[test]
fn domain_revision_normalization_profile_direct_config_only() {
    domain_revision_normalization_refusal("profile", true, false);
}
#[test]
fn domain_revision_normalization_generate_direct_config_only() {
    domain_revision_normalization_refusal("generate", true, false);
}
#[test]
fn domain_revision_normalization_profile_direct_encoded() {
    domain_revision_normalization_refusal("profile", true, true);
}
#[test]
fn domain_revision_normalization_generate_direct_encoded() {
    domain_revision_normalization_refusal("generate", true, true);
}

#[test]
fn domain_revision_normalization_noncarrier_and_local_diagnostics_remain_rich() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_config(
        &directory,
        "noncarrier-wide-variable.yaml",
        &domain_revision_normalization_source(BASE_CONFIG),
    );
    for warn in [false, true] {
        domain_revision_normalization_guard(
            directory.path(),
            &format!("w3-revision-normalization-noncarrier-local-{warn}"),
            &path,
            warn,
        );
        for leaf in ["profile", "generate"] {
            for direct in [false, true] {
                for encoded in [false, true] {
                    let label = format!(
                        "w3-revision-normalization-noncarrier-{leaf}-{direct}-{encoded}-{warn}"
                    );
                    let output = domain_revision_record(
                        directory.path(),
                        &label,
                        &domain_pool_privacy_args(&path, leaf, direct, encoded),
                        warn,
                    );
                    assert_eq!(output.status.code(), Some(1), "{output:?}");
                    let text = domain_revision_text(&output);
                    assert!(
                        text.contains("exceeds the 64-bit JSON value domain"),
                        "{text}"
                    );
                    assert!(
                        text.contains(DOMAIN_NORMALIZATION_PRIVATE_KEY),
                        "ordinary noncarrier normalization diagnostics must retain their detail: {text}"
                    );
                }
            }
        }
    }
}

fn domain_revision_safe_refusal_fixture(
    directory: &tempfile::TempDir,
    case: &str,
) -> (String, String, &'static str) {
    let mut positive: serde_json::Value =
        serde_yaml::from_str(&domain_pool_privacy_source(false)).unwrap();
    if case.starts_with("outer-") || case == "rendered-type" {
        let source = write_config(
            directory,
            &format!("{case}-base.yaml"),
            &domain_pool_privacy_source(false),
        );
        let output = domain_revision_record(
            directory.path(),
            &format!("w3-revision-safe-{case}-fixture"),
            &domain_pool_privacy_args(&source, "profile", false, false),
            false,
        );
        positive = rendered_cr(&output);
    }
    if case.starts_with("multi-run-") {
        positive["multiRun"] = serde_json::json!({"numRuns":1});
    }
    let mut negative = positive.clone();
    let expected = match case {
        "outer-resource" => {
            negative["spec"]["resourceMode"] = serde_json::json!({"safe-refusal-private-value-canary":"safe-refusal-private-value-canary"});
            "spec.resourceMode"
        }
        "outer-label" => {
            negative["metadata"]["labels"] =
                serde_json::json!({"safe-refusal-private-key-canary":17});
            "metadata.labels.*"
        }
        "endpoint-timeout" => {
            negative["benchmark"]["endpoint"]["timeout"] =
                serde_json::json!("safe-refusal-private-value-canary");
            "benchmark.endpoint.timeout"
        }
        "rendered-type" => {
            // A wrapped Authored carrier makes both CLI modes exercise the
            // phase-pinned post-render association check, not a bare-source
            // synthetic-dataset error from an unrelated lowering branch.
            assert_eq!(
                positive["spec"]["inlineRecords"]["entries"][0]["phase"],
                "authored"
            );
            negative["spec"]["benchmark"]["dataset"]["type"] =
                serde_json::json!("{{ 'synthetic' }}");
            "rendered inline records"
        }
        "path" => {
            negative["benchmark"]["dataset"]["path"] =
                serde_json::json!("/must-not-open-safe-refusal-private-path-canary");
            "inline records conflicts with a file path"
        }
        "ambiguous-owner" => {
            negative["benchmark"]["datasets"] =
                serde_json::json!([positive["benchmark"]["dataset"].clone()]);
            "ambiguous Kubernetes inline records owner"
        }
        "explicit-type" => {
            negative["benchmark"]["dataset"]["type"] = serde_json::json!(17);
            "inline records requires an explicit string dataset type"
        }
        "budget" => {
            use aiperf_core::kubernetes_contracts::inline_records::{
                InlineRecords, InlineRecordsError, InlineRecordsOwner, InlineRecordsPhase,
                MAX_INLINE_RECORDS_CR_BYTES,
            };
            let records = &mut negative["benchmark"]["dataset"]["records"];
            records[DOMAIN_POOL_PRIVATE_KEY][0]["text"] = serde_json::json!("");
            let base = serde_json::to_vec(records).unwrap().len();
            records[DOMAIN_POOL_PRIVATE_KEY][0]["text"] =
                serde_json::json!("x".repeat(MAX_INLINE_RECORDS_CR_BYTES - base - 64));
            let raw = serde_json::to_string(records).unwrap();
            assert_eq!(raw.len(), MAX_INLINE_RECORDS_CR_BYTES - 64);
            assert_eq!(
                InlineRecords::new(
                    InlineRecordsOwner::Dataset,
                    InlineRecordsPhase::Authored,
                    &raw
                )
                .unwrap_err(),
                InlineRecordsError::TooLarge,
                "fixture isolates carrier escaped-byte overhead, not invalid JSON or raw-source size"
            );
            "carriage budget"
        }
        "multi-run-routing" => {
            negative["multiRun"] = serde_json::json!({"numRuns":2});
            "aiperf kube sweep"
        }
        "multi-run-declaration" => {
            negative["multiRun"] = serde_json::Value::Null;
            "multi-run declaration must be a mapping"
        }
        _ => unreachable!(),
    };
    (positive.to_string(), negative.to_string(), expected)
}

fn domain_revision_safe_refusal(case: &str, leaf: &str, encodings: &[bool]) {
    let directory = tempfile::tempdir().unwrap();
    let (positive, negative, expected) = domain_revision_safe_refusal_fixture(&directory, case);
    let expected = if leaf == "generate" && case == "multi-run-routing" {
        "author other settings in the config"
    } else {
        expected
    };
    let positive = write_config(&directory, &format!("safe-{case}-valid.json"), &positive);
    let negative = write_config(&directory, &format!("safe-{case}-invalid.json"), &negative);
    let mut failures = Vec::new();
    for &encoded in encodings {
        for warn in [false, true] {
            let label = format!("w3-revision-safe-{case}-{leaf}-{encoded}-{warn}");
            let valid = domain_revision_record(
                directory.path(),
                &format!("{label}-valid"),
                &domain_pool_privacy_args(&positive, leaf, false, encoded),
                warn,
            );
            assert_eq!(
                valid.status.code(),
                Some(0),
                "positive same-family public control failed: {valid:?}"
            );
            assert!(String::from_utf8_lossy(&valid.stdout).contains(DOMAIN_POOL_PRIVATE_KEY));
            if case == "budget" {
                let local = domain_revision_record(
                    directory.path(),
                    &format!("{label}-local-valid-large"),
                    &["config", "validate", &negative],
                    warn,
                );
                assert_eq!(
                    local.status.code(),
                    Some(0),
                    "the carrier budget is not a new native benchmark limitation: {local:?}"
                );
            }
            if case == "endpoint-timeout" {
                let local = domain_revision_record(
                    directory.path(),
                    &format!("{label}-local-cause"),
                    &["config", "validate", &negative],
                    warn,
                );
                assert_eq!(local.status.code(), Some(1), "{local:?}");
                let text = domain_revision_text(&local);
                assert!(text.contains("benchmark.endpoint.timeout"), "{text}");
                assert!(
                    text.contains("safe-refusal-private-value-canary"),
                    "trusted local errors retain the offending value"
                );
            }
            if leaf == "generate" && case == "multi-run-routing" {
                let allowed = domain_revision_record(
                    directory.path(),
                    &format!("{label}-allowed-config-only-sweep"),
                    &domain_pool_privacy_args(&negative, leaf, false, false),
                    warn,
                );
                assert_eq!(
                    allowed.status.code(),
                    Some(0),
                    "config-only generate retains supported multi-run routing: {allowed:?}"
                );
                let document: serde_json::Value = serde_json::from_slice(&allowed.stdout).unwrap();
                assert_eq!(document["kind"], "AIPerfSweep");
                assert!(
                    document["spec"].get("inlineRecords").is_none(),
                    "sweeps remain unenrolled"
                );
            }
            let output = domain_revision_record(
                directory.path(),
                &format!("{label}-invalid"),
                &domain_pool_privacy_args(&negative, leaf, false, encoded),
                warn,
            );
            let expected_exit = if leaf == "generate" && case == "multi-run-routing" {
                2
            } else {
                1
            };
            assert_eq!(output.status.code(), Some(expected_exit), "{output:?}");
            assert!(
                output.stdout.is_empty(),
                "refusal must not emit a partial resource: {output:?}"
            );
            let text = domain_revision_text(&output);
            if !text.contains(expected) {
                failures.push(format!("{label}: missing safe field/remedy {expected:?}"));
            }
            for canary in [
                DOMAIN_POOL_PRIVATE_KEY,
                "safe-refusal-private-value-canary",
                "safe-refusal-private-key-canary",
                "safe-refusal-private-path-canary",
            ] {
                domain_revision_leaks(&label, &output, canary, &mut failures);
            }
        }
    }
    assert!(
        failures.is_empty(),
        "safe typed/static refusal regression: {failures:?}"
    );
}

#[test]
fn domain_revision_safe_outer_resource_field_survives_encoding() {
    domain_revision_safe_refusal("outer-resource", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_outer_label_field_survives_encoding() {
    domain_revision_safe_refusal("outer-label", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_endpoint_timeout_field_survives_materialization() {
    domain_revision_safe_refusal("endpoint-timeout", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_rendered_type_refusal_survives_materialization() {
    domain_revision_safe_refusal("rendered-type", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_path_conflict_survives_encoding() {
    domain_revision_safe_refusal("path", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_ambiguous_owner_survives_encoding() {
    domain_revision_safe_refusal("ambiguous-owner", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_explicit_string_type_refusal_survives_encoding() {
    domain_revision_safe_refusal("explicit-type", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_carrier_budget_refusal_survives_encoding() {
    domain_revision_safe_refusal("budget", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_multirun_routing_remedy_survives_encoding() {
    domain_revision_safe_refusal("multi-run-routing", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_multirun_declaration_remedy_survives_encoding() {
    domain_revision_safe_refusal("multi-run-declaration", "profile", &[false, true]);
}
#[test]
fn domain_revision_safe_generate_multirun_usage_keeps_exit_and_supported_routing() {
    domain_revision_safe_refusal("multi-run-routing", "generate", &[true]);
}

fn domain_revision_static_carrier_refusal(case: &str) {
    use aiperf_core::kubernetes_contracts::inline_records::{InlineRecords, InlineRecordsPhase};
    let directory = tempfile::tempdir().unwrap();
    let bare: serde_json::Value = serde_yaml::from_str(&domain_pool_privacy_source(false)).unwrap();
    let records = bare["benchmark"]["dataset"]["records"].clone();
    let expected_records = serde_json::to_string(&records).unwrap();
    let source = write_config(&directory, "static-carrier-base.json", &bare.to_string());
    let fixture = domain_revision_record(
        directory.path(),
        &format!("w3-revision-static-{case}-fixture"),
        &domain_pool_privacy_args(&source, "generate", false, false),
        false,
    );
    let job = rendered_cr(&fixture);
    let carrier = job["spec"]["inlineRecords"].clone();
    let digest = carrier["entries"][0]["digest"].as_str().unwrap();
    let mut positive = if case == "bare-placement" { bare } else { job };
    if case == "sweep-carriage" {
        positive["spec"]["multiRun"] = serde_json::json!({"numRuns":1});
    }
    let mut negative = positive.clone();
    let (field_code, rule) = match case {
        "sweep-carriage" => {
            // An explicit sweep bypasses single-job disclosure provenance.
            // Repeats without a sweep exercise this guarded static refusal.
            negative["spec"]["multiRun"] = serde_json::json!({"numRuns":2});
            (
                "spec.inlineRecords (Unsupported)",
                "inline records carriage is not supported for sweeps",
            )
        }
        "bare-placement" => {
            negative["inlineRecords"] = carrier.clone();
            (
                "inlineRecords (Unsupported)",
                "inlineRecords belongs to an AIPerfJob spec, not Config-v2 authoring",
            )
        }
        "competing-source" => {
            negative["spec"]["benchmark"]["dataset"]["records"] = records;
            (
                "spec.inlineRecords (Conflict)",
                "inline records conflicts with another dataset source",
            )
        }
        _ => unreachable!(),
    };
    let positive = write_config(
        &directory,
        "static-carrier-valid.json",
        &positive.to_string(),
    );
    let negative = write_config(
        &directory,
        "static-carrier-invalid.json",
        &negative.to_string(),
    );
    for warn in [false, true] {
        let label = format!("w3-revision-static-{case}-{warn}");
        let valid = domain_revision_record(
            directory.path(),
            &format!("{label}-valid"),
            &domain_pool_privacy_args(&positive, "generate", false, false),
            warn,
        );
        let document = rendered_cr(&valid);
        assert_eq!(document["kind"], "AIPerfJob");
        let retained: InlineRecords =
            serde_json::from_value(document["spec"]["inlineRecords"].clone()).unwrap();
        retained
            .validate_benchmark(&document["spec"]["benchmark"])
            .unwrap();
        assert_eq!(retained.entry().json(), expected_records);
        assert_eq!(retained.entry().phase(), InlineRecordsPhase::Authored);
        let output = domain_revision_record(
            directory.path(),
            &format!("{label}-invalid"),
            &domain_pool_privacy_args(&negative, "generate", false, false),
            warn,
        );
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let text = domain_revision_text(&output);
        assert!(text.contains(field_code) && text.contains(rule), "{text}");
        assert!(!text.contains(DOMAIN_POOL_PRIVATE_KEY), "{text}");
        assert!(
            !text.contains(digest),
            "carrier digest is not diagnostic data"
        );
    }
}

#[test]
fn domain_revision_static_sweep_carriage_refusal_keeps_closed_remedy() {
    domain_revision_static_carrier_refusal("sweep-carriage");
}

#[test]
fn domain_revision_static_bare_carrier_placement_refusal_keeps_closed_remedy() {
    domain_revision_static_carrier_refusal("bare-placement");
}

#[test]
fn domain_revision_static_competing_source_refusal_keeps_closed_remedy() {
    domain_revision_static_carrier_refusal("competing-source");
}

#[test]
fn domain_revision_plural_raw_records_budget_refusal_keeps_size_code() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase, MAX_INLINE_RECORDS_CR_BYTES,
    };
    let directory = tempfile::tempdir().unwrap();
    let mut positive: serde_json::Value =
        serde_yaml::from_str(&domain_pool_privacy_source(false)).unwrap();
    // Plural authoring requires a name; singular shorthand does not.
    positive["benchmark"]["dataset"]["name"] = serde_json::json!("main");
    let dataset = positive["benchmark"]
        .as_object_mut()
        .unwrap()
        .remove("dataset")
        .unwrap();
    positive["benchmark"]["datasets"] = serde_json::json!([dataset]);
    let expected_records =
        serde_json::to_string(&positive["benchmark"]["datasets"][0]["records"]).unwrap();
    let mut negative = positive.clone();
    let records = &mut negative["benchmark"]["datasets"][0]["records"];
    records[DOMAIN_POOL_PRIVATE_KEY][0]["text"] = serde_json::json!("");
    let base = serde_json::to_vec(records).unwrap().len();
    records[DOMAIN_POOL_PRIVATE_KEY][0]["text"] =
        serde_json::json!("x".repeat(MAX_INLINE_RECORDS_CR_BYTES + 64 - base));
    assert_eq!(
        serde_json::to_vec(records).unwrap().len(),
        MAX_INLINE_RECORDS_CR_BYTES + 64
    );
    let negative = negative.to_string();
    assert!(
        negative.len() < 4 * 1024 * 1024,
        "fixture remains below the independent kube source-file bound"
    );
    let positive = write_config(
        &directory,
        "plural-budget-valid.json",
        &positive.to_string(),
    );
    let negative = write_config(&directory, "plural-budget-invalid.json", &negative);
    for warn in [false, true] {
        let label = format!("w3-revision-plural-raw-budget-{warn}");
        let valid = domain_revision_record(
            directory.path(),
            &format!("{label}-valid"),
            &domain_pool_privacy_args(&positive, "generate", false, false),
            warn,
        );
        let document = rendered_cr(&valid);
        assert_eq!(document["kind"], "AIPerfJob");
        let carrier: InlineRecords =
            serde_json::from_value(document["spec"]["inlineRecords"].clone()).unwrap();
        carrier
            .validate_benchmark(&document["spec"]["benchmark"])
            .unwrap();
        assert_eq!(carrier.entry().owner(), InlineRecordsOwner::Datasets);
        assert_eq!(carrier.entry().phase(), InlineRecordsPhase::Authored);
        assert_eq!(carrier.entry().json(), expected_records);
        let local = domain_revision_record(
            directory.path(),
            &format!("{label}-local-valid-large"),
            &["config", "validate", &negative],
            warn,
        );
        assert_eq!(
            local.status.code(),
            Some(0),
            "the existing carrier budget does not narrow native benchmark inputs: {local:?}"
        );
        let output = domain_revision_record(
            directory.path(),
            &format!("{label}-invalid"),
            &domain_pool_privacy_args(&negative, "generate", false, false),
            warn,
        );
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let text = domain_revision_text(&output);
        assert!(
            text.contains("benchmark (TooLarge)") && text.contains("raw JSON limit exceeded"),
            "{text}"
        );
        assert!(
            !text.contains("benchmark.dataset.records"),
            "a plural source must not acquire a nonexistent singular diagnostic field: {text}"
        );
        assert!(!text.contains(DOMAIN_POOL_PRIVATE_KEY), "{text}");
        assert!(
            !text.contains(&"x".repeat(128)),
            "records text is not diagnostic data"
        );
    }
}

#[test]
fn domain_revision_untrusted_multirun_messages_never_become_static_safe_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let mut positive: serde_json::Value =
        serde_yaml::from_str(&domain_pool_privacy_source(false)).unwrap();
    positive["multiRun"] = serde_json::json!({"numRuns":1});
    let expected_records =
        serde_json::to_string(&positive["benchmark"]["dataset"]["records"]).unwrap();
    let valid = write_config(
        &directory,
        "untrusted-multirun-valid.json",
        &positive.to_string(),
    );
    let mut failures = Vec::new();
    for case in ["unknown-key", "range-value"] {
        let mut negative = positive.clone();
        negative["multiRun"] = if case == "unknown-key" {
            serde_json::json!({"untrusted-multirun-private-canary":42})
        } else {
            serde_json::json!({"numRuns":99})
        };
        let negative = write_config(
            &directory,
            &format!("untrusted-multirun-{case}.json"),
            &negative.to_string(),
        );
        for encoded in [false, true] {
            for warn in [false, true] {
                let label = format!("w3-revision-untrusted-multirun-{case}-{encoded}-{warn}");
                let positive = domain_revision_record(
                    directory.path(),
                    &format!("{label}-valid"),
                    &domain_pool_privacy_args(&valid, "generate", false, encoded),
                    warn,
                );
                assert_eq!(positive.status.code(), Some(0), "{positive:?}");
                // The generate leaf emits the oracle's YAML spelling; the
                // profile preview emits JSON. YAML 1.2 parses both.
                let document: serde_json::Value = serde_yaml::from_slice(&positive.stdout)
                    .expect("successful benign multi-run producer emits a complete resource");
                assert_eq!(document["kind"], "AIPerfJob");
                assert_eq!(document["apiVersion"], "aiperf.nvidia.com/v1alpha1");
                let carrier: aiperf_core::kubernetes_contracts::inline_records::InlineRecords =
                    serde_json::from_value(document["spec"]["inlineRecords"].clone()).unwrap();
                carrier
                    .validate_benchmark(&document["spec"]["benchmark"])
                    .unwrap();
                assert_eq!(carrier.entry().json(), expected_records);
                assert_eq!(
                    carrier.entry().phase(),
                    if encoded {
                        aiperf_core::kubernetes_contracts::inline_records::InlineRecordsPhase::Effective
                    } else {
                        aiperf_core::kubernetes_contracts::inline_records::InlineRecordsPhase::Authored
                    },
                );
                let output = domain_revision_record(
                    directory.path(),
                    &format!("{label}-invalid"),
                    &domain_pool_privacy_args(&negative, "generate", false, encoded),
                    warn,
                );
                assert_eq!(output.status.code(), Some(1), "{output:?}");
                assert!(output.stdout.is_empty());
                let text = domain_revision_text(&output);
                let (field, rule) = if case == "unknown-key" {
                    ("multiRun.*", "unknown multi-run field")
                } else {
                    ("multiRun.numRuns", "allowed range 1..=10")
                };
                assert!(
                    !text.trim().is_empty() && text.contains(field) && text.contains(rule),
                    "hostile declaration retains a closed field/rule diagnostic: {text}",
                );
                assert!(
                    !text.contains("99"),
                    "authored range value is not diagnostic vocabulary"
                );
                for canary in [
                    DOMAIN_POOL_PRIVATE_KEY,
                    "untrusted-multirun-private-canary",
                    "numRuns 99",
                ] {
                    domain_revision_leaks(&label, &output, canary, &mut failures);
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "arbitrary multi-run error strings must not be blessed as safe: {failures:?}"
    );
}

#[test]
fn domain_inline_local_full_domain_native_validation_and_materialization() {
    let directory = tempfile::tempdir().expect("W3 local fixtures");
    for (index, ids) in DOMAIN_RECORD_PAIRS.into_iter().enumerate() {
        let config = write_config(
            &directory,
            &format!("local-{index}.yaml"),
            &domain_inline_config(ids),
        );
        domain_local_records(directory.path(), &format!("local-{index}"), &config, ids);
    }
}

/// Public carrier controls: the operator-route manifest and its encoded
/// variant both carry the records. Raw structured and nonrecord guards are
/// separate negative tests.
#[test]
fn domain_inline_operator_current_boundary_controls() {
    let directory = tempfile::tempdir().expect("W3 operator fixtures");
    for (index, ids) in DOMAIN_RECORD_PAIRS.into_iter().enumerate() {
        let config = write_config(
            &directory,
            &format!("operator-{index}.yaml"),
            &domain_inline_config(ids),
        );
        domain_local_records(directory.path(), &format!("operator-{index}"), &config, ids);
        for (route, overrides) in [
            ("authored", &[][..]),
            ("encoded", &["--concurrency", "1"][..]),
        ] {
            let output = aiperf(&encode_args(&config, overrides), &[]);
            domain_observe(
                directory.path(),
                &format!("operator-{index}-{route}"),
                &output,
            );
            rendered_cr(&output);
            let text = std::str::from_utf8(&output.stdout).expect("CR UTF-8");
            domain_assert_records(&domain_authored_records(text), ids);
        }
        assert_eq!(
            fs::read_to_string(&config).expect("unchanged authored source"),
            domain_inline_config(ids),
            "no source rewrite or manual dataset extraction"
        );
        let entries: Vec<_> = fs::read_dir(directory.path())
            .expect("fixture directory")
            .map(|entry| entry.expect("fixture entry").path())
            .filter(|path| path.file_name().is_none_or(|name| name != "evidence"))
            .collect();
        assert_eq!(
            entries.len(),
            index + 1,
            "no extracted dataset beside the original config"
        );
        assert!(entries.iter().all(|path| {
            path.extension()
                .is_some_and(|extension| extension == "yaml")
        }));
    }
}

#[cfg(feature = "distributed")]
#[test]
fn domain_inline_direct_preview_preserves_the_full_numeric_domain() {
    use serde::Deserialize as _;
    let directory = tempfile::tempdir().expect("W3 direct fixtures");
    for index in [1, 2] {
        let ids = DOMAIN_RECORD_PAIRS[index];
        let config = write_config(
            &directory,
            &format!("direct-{index}.yaml"),
            &domain_inline_config(ids),
        );
        domain_local_records(directory.path(), &format!("direct-{index}"), &config, ids);
        let mut args = encode_args(&config, &[]);
        *args
            .iter_mut()
            .find(|arg| **arg == "--operator")
            .expect("operator switch") = "--no-operator";
        let output = aiperf(&args, &[]);
        domain_observe(directory.path(), &format!("direct-{index}"), &output);
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        let documents: Vec<serde_json::Value> =
            serde_yaml::Deserializer::from_slice(&output.stdout)
                .map(|document| serde_json::Value::deserialize(document).expect("direct manifest"))
                .collect();
        let carriers: Vec<_> = documents
            .iter()
            .filter_map(|document| {
                document
                    .pointer("/data/run_config.json")
                    .and_then(serde_json::Value::as_str)
            })
            .collect();
        assert_eq!(carriers.len(), 1, "one opaque controller input");
        assert_eq!(
            domain_raw_at(carriers[0], &["kind"]),
            r#""aiperf.controller-projection""#
        );
        domain_assert_records(
            &domain_raw_at(
                carriers[0],
                &["projection", "run", "cfg", "datasets", "0", "records"],
            ),
            ids,
        );
    }
}

/// `generate` shares the profile producer but has its own public router;
/// all three numeric witnesses must retain exact carried records.
#[test]
fn domain_inline_generate_matches_public_operator_boundaries() {
    let directory = tempfile::tempdir().expect("W3 generate fixtures");
    for (index, ids) in DOMAIN_RECORD_PAIRS.into_iter().enumerate() {
        let config = write_config(
            &directory,
            &format!("generate-{index}.yaml"),
            &domain_inline_config(ids),
        );
        let mut args = encode_args(&config, &[]);
        args[1] = "generate";
        args.retain(|arg| *arg != "--manifest-dry-run");
        let output = aiperf(&args, &[]);
        domain_observe(directory.path(), &format!("generate-{index}"), &output);
        rendered_cr(&output);
        // The generate leaf's public byte shape is the oracle's YAML
        // spelling (`yaml.dump(cr, sys.stdout)`), pinned by the oracle's
        // own test suite.
        assert!(
            std::str::from_utf8(&output.stdout)
                .expect("generate CR UTF-8")
                .starts_with("apiVersion: aiperf.nvidia.com/v1alpha1\n"),
            "generate emits the oracle's YAML spelling"
        );
        domain_assert_records(
            &domain_authored_records(std::str::from_utf8(&output.stdout).expect("CR UTF-8")),
            ids,
        );
    }
}

/// A bare Config-v2 document with inline records must reach the public
/// manifest with the full numeric domain.
#[test]
fn domain_inline_automatic_full_domain_manifest_success() {
    let directory = tempfile::tempdir()
        .expect("W3 promoted capability fixture")
        .keep();
    // Establish every local positive premise before asserting public success;
    // setup success alone never proves automatic inline carriage.
    let mut configs = Vec::new();
    for (index, ids) in DOMAIN_RECORD_PAIRS.into_iter().enumerate() {
        let path = directory.join(format!("success-{index}.yaml"));
        fs::write(&path, domain_inline_config(ids)).expect("write original inline source");
        let config = path.to_string_lossy().into_owned();
        domain_local_records(&directory, &format!("success-{index}"), &config, ids);
        configs.push(config);
    }
    // Capture BOTH wide witnesses and both public branches before the first
    // desired-success assertion; retain every real producer output.
    let outputs: Vec<_> = configs
        .iter()
        .enumerate()
        .flat_map(|(index, config)| {
            [
                ("authored", &[][..]),
                ("encoded", &["--concurrency", "1"][..]),
            ]
            .into_iter()
            .map(move |(route, overrides)| (index, config, route, overrides))
        })
        .map(|(index, config, route, overrides)| {
            let output = aiperf(&encode_args(config, overrides), &[]);
            domain_observe(&directory, &format!("success-{index}-{route}"), &output);
            (index, output)
        })
        .collect();
    for (index, output) in outputs {
        assert_eq!(
            output.status.code(),
            Some(0),
            "W3 automatic carriage after native local positives: pair {index}: {output:?}"
        );
        assert!(
            !output.stdout.is_empty(),
            "automatic public manifest required"
        );
        domain_assert_records(
            &domain_authored_records(std::str::from_utf8(&output.stdout).unwrap()),
            DOMAIN_RECORD_PAIRS[index],
        );
    }
}

#[test]
fn domain_inline_source_replacement_erases_old_carrier() {
    let directory = tempfile::tempdir().unwrap();
    let source = domain_inline_config(DOMAIN_RECORD_PAIRS[2]);
    let config = write_config(&directory, "source.yaml", &source);
    let records = source
        .lines()
        .find_map(|line| line.trim().strip_prefix("records: "))
        .unwrap();
    let replacement = directory.path().join("replacement.json");
    fs::write(&replacement, records).unwrap();
    let output = aiperf(
        &encode_args(&config, &["--input-file", replacement.to_str().unwrap()]),
        &[],
    );
    let job = rendered_cr(&output);
    assert!(job["spec"].get("inlineRecords").is_none());
    let dataset = job["spec"]["benchmark"]
        .get("dataset")
        .unwrap_or(&job["spec"]["benchmark"]["datasets"][0]);
    assert_eq!(dataset["path"], replacement.to_str().unwrap());
    assert!(dataset.get("records").is_none());
    assert!(!String::from_utf8_lossy(&output.stdout).contains(DOMAIN_RECORD_PAIRS[2][0]));
}

#[test]
fn domain_inline_option_overrides_retain_records_and_final_owner() {
    use aiperf_core::kubernetes_contracts::inline_records::{
        InlineRecords, InlineRecordsOwner, InlineRecordsPhase,
    };
    let directory = tempfile::tempdir().unwrap();
    for plural in [false, true] {
        let mut source = domain_inline_config(DOMAIN_RECORD_PAIRS[2]);
        if plural {
            let mut dataset = false;
            source = source
                .lines()
                .map(|line| {
                    if line == "  dataset:" {
                        dataset = true;
                        return "  datasets:\n    - name: retained".to_owned();
                    }
                    if line.starts_with("  phases:") {
                        dataset = false;
                    }
                    if dataset {
                        format!("  {line}")
                    } else {
                        line.to_owned()
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
        }
        let config = write_config(
            &directory,
            if plural {
                "plural.yaml"
            } else {
                "singular.yaml"
            },
            &source,
        );
        for overrides in [&[][..], &["--concurrency", "2"][..]] {
            let output = aiperf(
                &encode_args(&config, overrides),
                &[("AIPERF_ENDPOINT__STREAMING", "false")],
            );
            let job = rendered_cr(&output);
            let carrier: InlineRecords =
                serde_json::from_value(job["spec"]["inlineRecords"].clone()).unwrap();
            assert_eq!(carrier.entry().phase(), InlineRecordsPhase::Effective);
            assert_eq!(
                carrier.entry().owner(),
                if plural {
                    InlineRecordsOwner::Datasets
                } else {
                    InlineRecordsOwner::Dataset
                }
            );
            domain_assert_records(carrier.entry().json(), DOMAIN_RECORD_PAIRS[2]);
            assert_eq!(job["spec"]["benchmark"]["endpoint"]["streaming"], false);
        }
    }
}

#[test]
fn domain_inline_wrapped_cr_cli_overlay_keeps_phase_and_records_sibling_context() {
    use aiperf_core::kubernetes_contracts::inline_records::{InlineRecords, InlineRecordsPhase};
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(
        &directory,
        "source.yaml",
        &domain_inline_config(DOMAIN_RECORD_PAIRS[2]),
    );
    let initial = aiperf(&encode_args(&config, &[]), &[]);
    let base = rendered_cr(&initial);
    let original: InlineRecords =
        serde_json::from_value(base["spec"]["inlineRecords"].clone()).unwrap();
    for phase in [InlineRecordsPhase::Authored, InlineRecordsPhase::Effective] {
        for with_sections in [false, true] {
            let mut job = base.clone();
            job["spec"]["benchmark"]["model"] = serde_json::json!("{{ dataset.records[0].model }}");
            if with_sections {
                job["spec"]["multiRun"] = serde_json::json!({"numRuns":1});
                job["spec"]["plot"] = serde_json::json!({"visualization":{}, "settings":{"server_metrics_downsampling":{"window_size_seconds":"{{ dataset.records[0].window }}"}}});
            }
            let literal = if phase == InlineRecordsPhase::Effective {
                "{{ missing_literal }} ${DOMAIN_MISSING_LITERAL}"
            } else {
                "{{ '{{' ~ ' missing_literal }}' }} {{ '$' ~ '{DOMAIN_MISSING_LITERAL}' }}"
            };
            let records = original.entry().json().replacen(
                "\"id\":\"root\",",
                &format!(
                    "\"id\":\"root\",\"model\":\"m\",\"window\":1.5,\"literal\":{},",
                    serde_json::to_string(literal).unwrap()
                ),
                1,
            );
            job["spec"]["inlineRecords"] = serde_json::to_value(
                InlineRecords::new(original.entry().owner(), phase, &records).unwrap(),
            )
            .unwrap();
            let path = write_config(
                &directory,
                &format!("wrapped-{phase:?}-{with_sections}.json"),
                &job.to_string(),
            );
            let output = aiperf(
                &encode_args(&path, &["--concurrency", "2"]),
                &[("AIPERF_ENDPOINT__STREAMING", "false")],
            );
            let emitted = rendered_cr(&output);
            let carrier: InlineRecords =
                serde_json::from_value(emitted["spec"]["inlineRecords"].clone()).unwrap();
            assert_eq!(carrier.entry().phase(), InlineRecordsPhase::Effective);
            domain_assert_records(carrier.entry().json(), DOMAIN_RECORD_PAIRS[2]);
            assert!(
                carrier
                    .entry()
                    .json()
                    .contains("{{ missing_literal }} ${DOMAIN_MISSING_LITERAL}")
            );
            assert_eq!(emitted["spec"]["benchmark"]["endpoint"]["streaming"], false);
            assert!(
                emitted["spec"].get("plot").is_none(),
                "local plot receipt remains deliberately dropped"
            );
        }
    }
}

#[cfg(feature = "distributed")]
#[test]
fn domain_inline_encoded_direct_preview_keeps_internal_carrier_and_pull_references() {
    use serde::Deserialize as _;
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(
        &directory,
        "source.yaml",
        &domain_inline_config(DOMAIN_RECORD_PAIRS[2]),
    );
    for extra in [
        &["--concurrency", "2"][..],
        &["--image-pull-secrets", "registry-pull"][..],
    ] {
        let mut args = encode_args(&config, extra);
        *args.iter_mut().find(|arg| **arg == "--operator").unwrap() = "--no-operator";
        let output = aiperf(&args, &[]);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let documents: Vec<serde_json::Value> =
            serde_yaml::Deserializer::from_slice(&output.stdout)
                .map(|document| serde_json::Value::deserialize(document).unwrap())
                .collect();
        let run = documents
            .iter()
            .find_map(|document| {
                document
                    .pointer("/data/run_config.json")
                    .and_then(serde_json::Value::as_str)
            })
            .unwrap();
        domain_assert_records(
            &domain_raw_at(
                run,
                &["projection", "run", "cfg", "datasets", "0", "records"],
            ),
            DOMAIN_RECORD_PAIRS[2],
        );
        if extra[0] == "--image-pull-secrets" {
            assert!(String::from_utf8_lossy(&output.stdout).contains("registry-pull"));
        }
    }
}

#[cfg(feature = "distributed")]
#[test]
fn domain_inline_direct_raw_cr_retains_authored_name_image_and_exact_projection() {
    use serde::Deserialize as _;
    let directory = tempfile::tempdir().unwrap();
    let source = domain_inline_config(DOMAIN_RECORD_PAIRS[2]);
    let cr = format!(
        "apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfJob\nmetadata: {{name: authored-inline}}\nspec:\n  image: registry.example/authored:test\n{}",
        source
            .lines()
            .map(|line| format!("  {line}\n"))
            .collect::<String>()
    );
    let config = write_config(&directory, "raw-cr.yaml", &cr);
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--no-operator",
            "--manifest-dry-run",
            "--config",
            &config,
            "-n",
            "bench-ns",
        ],
        &[],
    );
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let documents: Vec<serde_json::Value> = serde_yaml::Deserializer::from_slice(&output.stdout)
        .map(|document| serde_json::Value::deserialize(document).unwrap())
        .collect();
    let jobset = documents
        .iter()
        .find(|document| document["kind"] == "JobSet")
        .unwrap();
    assert_eq!(jobset["metadata"]["name"], "aiperf-authored-inline");
    assert!(String::from_utf8_lossy(&output.stdout).contains("registry.example/authored:test"));
    let run = documents
        .iter()
        .find_map(|document| {
            document
                .pointer("/data/run_config.json")
                .and_then(serde_json::Value::as_str)
        })
        .unwrap();
    domain_assert_records(
        &domain_raw_at(
            run,
            &["projection", "run", "cfg", "datasets", "0", "records"],
        ),
        DOMAIN_RECORD_PAIRS[2],
    );
}

#[test]
fn local_no_sweep_table_aliases_never_leak_into_encoded_specs() {
    let directory = tempfile::tempdir().unwrap();
    for alias in ["noSweepTable", "no_sweep_table"] {
        for inline in [false, true] {
            let base = if inline {
                domain_inline_config(DOMAIN_RECORD_PAIRS[2])
            } else {
                BASE_CONFIG.to_owned()
            };
            let source = format!("{alias}: true\n{base}");
            let path = write_config(&directory, &format!("{alias}-{inline}.yaml"), &source);
            let output = aiperf(&encode_args(&path, &["--concurrency", "2"]), &[]);
            let document = rendered_cr(&output);
            assert!(document["spec"].get("noSweepTable").is_none());
            assert!(document["spec"].get("no_sweep_table").is_none());
            assert_eq!(document["spec"].get("inlineRecords").is_some(), inline);
            if inline {
                domain_assert_records(
                    &domain_authored_records(std::str::from_utf8(&output.stdout).unwrap()),
                    DOMAIN_RECORD_PAIRS[2],
                );
            }
        }
    }
}

#[test]
fn local_no_sweep_table_aliases_drop_from_config_only_profile_and_generate() {
    let directory = tempfile::tempdir().unwrap();
    let empty_path = tempfile::tempdir().unwrap();
    for alias in ["noSweepTable", "no_sweep_table"] {
        for inline in [false, true] {
            let base = if inline {
                domain_inline_config(DOMAIN_RECORD_PAIRS[2])
            } else {
                BASE_CONFIG.to_owned()
            };
            let path = write_config(
                &directory,
                &format!("config-only-{alias}-{inline}.yaml"),
                &format!("{alias}: true\n{base}"),
            );
            for leaf in ["profile", "generate"] {
                let mut args = encode_args(&path, &[]);
                args[1] = leaf;
                if leaf == "generate" {
                    args.retain(|arg| *arg != "--manifest-dry-run");
                }
                // No benchmark CLI flag or inherited AIPERF_* overlay may
                // accidentally route this control through the encoder.
                let output = Command::new(crate::native_executable::binary(env!(
                    "CARGO_BIN_EXE_aiperf"
                )))
                .args(&args)
                .env_clear()
                .env("PATH", empty_path.path())
                .output()
                .unwrap();
                let document = rendered_cr(&output);
                assert!(document["spec"].get("noSweepTable").is_none());
                assert!(document["spec"].get("no_sweep_table").is_none());
                assert_eq!(document["spec"].get("inlineRecords").is_some(), inline);
                if inline {
                    domain_assert_records(
                        &domain_authored_records(std::str::from_utf8(&output.stdout).unwrap()),
                        DOMAIN_RECORD_PAIRS[2],
                    );
                }
            }
        }
    }
}

#[test]
fn public_validate_retains_inline_carrier_authority_in_both_modes() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_config(
        &directory,
        "validate-source.yaml",
        &domain_inline_config(DOMAIN_RECORD_PAIRS[2]),
    );
    let generated = aiperf(&encode_args(&path, &[]), &[]);
    let original = rendered_cr(&generated);
    for mutation in [
        "valid",
        "valid-env",
        "valid-jinja",
        "nonfile",
        "effective-template",
        "digest",
        "owner",
        "path",
        "records",
        "phase",
        "sweep",
    ] {
        let mut document = original.clone();
        match mutation {
            "valid" => {}
            "valid-env" | "valid-jinja" | "nonfile" | "effective-template" => {
                use aiperf_core::kubernetes_contracts::inline_records::{
                    InlineRecords, InlineRecordsPhase,
                };
                let carrier: InlineRecords =
                    serde_json::from_value(original["spec"]["inlineRecords"].clone()).unwrap();
                let dataset_type = match mutation {
                    "valid-env" => "${DOMAIN_DATASET_TYPE:file}",
                    "nonfile" => "{{ 'synthetic' }}",
                    _ => "{{ 'file' }}",
                };
                document["spec"]["benchmark"]["dataset"]["type"] = serde_json::json!(dataset_type);
                document["spec"]["inlineRecords"] = serde_json::to_value(
                    InlineRecords::new(
                        carrier.entry().owner(),
                        if mutation == "effective-template" {
                            InlineRecordsPhase::Effective
                        } else {
                            InlineRecordsPhase::Authored
                        },
                        carrier.entry().json(),
                    )
                    .unwrap(),
                )
                .unwrap();
            }
            "digest" => {
                document["spec"]["inlineRecords"]["entries"][0]["digest"] =
                    serde_json::json!("sha256:validator-private-canary")
            }
            "owner" => {
                use aiperf_core::kubernetes_contracts::inline_records::{
                    InlineRecords, InlineRecordsOwner,
                };
                let entry = &original["spec"]["inlineRecords"]["entries"][0];
                document["spec"]["inlineRecords"] = serde_json::to_value(
                    InlineRecords::new(
                        InlineRecordsOwner::Datasets,
                        serde_json::from_value(entry["phase"].clone()).unwrap(),
                        entry["json"].as_str().unwrap(),
                    )
                    .unwrap(),
                )
                .unwrap();
            }
            "path" => {
                document["spec"]["benchmark"]["dataset"]["path"] =
                    serde_json::json!("/must-not-open-validator-private-canary")
            }
            "records" => {
                document["spec"]["benchmark"]["dataset"]["records"] = serde_json::json!([])
            }
            "phase" => {
                document["spec"]["inlineRecords"]["entries"][0]["phase"] =
                    serde_json::json!("validator-private-canary")
            }
            "sweep" => document["kind"] = serde_json::json!("AIPerfSweep"),
            _ => unreachable!(),
        }
        let file = write_config(
            &directory,
            &format!("validate-{mutation}.json"),
            &document.to_string(),
        );
        let valid = matches!(mutation, "valid" | "valid-env" | "valid-jinja");
        for strict in [false, true] {
            let mut args = vec!["kube", "validate", "--files", &file, "--output", "json"];
            if strict {
                args.push("--strict");
            }
            let output = aiperf(&args, &[]);
            assert_eq!(
                output.status.code(),
                Some(if valid { 0 } else { 1 }),
                "{mutation}, strict={strict}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let reports: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(reports[0]["passed"], valid);
            if valid {
                assert_eq!(reports[0]["warnings"], serde_json::json!([]));
            }
            for bytes in [&output.stdout, &output.stderr] {
                assert!(!String::from_utf8_lossy(bytes).contains("validator-private-canary"));
            }
        }
    }
}

#[test]
fn carrier_outer_contract_diagnostics_name_safe_fields_not_authored_values_or_map_keys() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_config(
        &directory,
        "diagnostic-source.yaml",
        &domain_inline_config(DOMAIN_RECORD_PAIRS[0]),
    );
    let original = rendered_cr(&aiperf(&encode_args(&path, &[]), &[]));
    for field in ["resourceMode", "labels"] {
        let mut document = original.clone();
        let expected_path = if field == "resourceMode" {
            // The outer DTO accepts arbitrary strings here; use a real
            // typed-shape failure rather than assuming a closed enum.
            document["spec"][field] = serde_json::json!({"outer-contract-private-canary":"outer-contract-private-canary"});
            "spec.resourceMode"
        } else {
            document["metadata"][field] = serde_json::json!({"outer-contract-private-canary":17});
            "metadata.labels.*"
        };
        let path = write_config(
            &directory,
            &format!("diagnostic-{field}.json"),
            &document.to_string(),
        );
        let output = aiperf(&encode_args(&path, &[]), &[]);
        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(expected_path), "{stderr}");
        assert!(!stderr.contains("outer-contract-private-canary"));
        assert!(
            !stderr.contains("inline records contract"),
            "unrelated failures must remain actionable: {stderr}"
        );
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn public_carrier_validate_uses_safe_canonical_field_and_environment_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let path = write_config(
        &directory,
        "canonical-source.yaml",
        &domain_inline_config(DOMAIN_RECORD_PAIRS[0]),
    );
    let original = rendered_cr(&aiperf(&encode_args(&path, &[]), &[]));
    for (case, expected) in [
        ("timeout", "benchmark.endpoint.timeout"),
        ("open-map", "benchmark.otel.resourceAttributes.*"),
        ("env-default", "environment reference requires a default"),
    ] {
        let mut document = original.clone();
        match case {
            "timeout" => {
                document["spec"]["benchmark"]["endpoint"]["timeout"] =
                    serde_json::json!("canonical-private-canary")
            }
            "open-map" => {
                document["spec"]["benchmark"]["otel"] = serde_json::json!({"metricsUrl":"http://otel:4317", "resourceAttributes":{"canonical-private-canary":42}})
            }
            "env-default" => {
                document["spec"]["benchmark"]["model"] =
                    serde_json::json!("${DOMAIN_CANONICAL_PRIVATE_CANARY}")
            }
            _ => unreachable!(),
        }
        let path = write_config(
            &directory,
            &format!("canonical-{case}.json"),
            &document.to_string(),
        );
        for strict in [false, true] {
            let mut args = vec!["kube", "validate", "--files", &path, "--output", "json"];
            if strict {
                args.push("--strict");
            }
            let output = aiperf(&args, &[]);
            assert_eq!(output.status.code(), Some(1));
            let reports: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(reports[0]["passed"], false);
            assert!(
                reports[0]["errors"].to_string().contains(expected),
                "{reports}"
            );
            for bytes in [&output.stdout, &output.stderr] {
                let text = String::from_utf8_lossy(bytes);
                assert!(!text.contains("canonical-private-canary"));
                assert!(!text.contains("DOMAIN_CANONICAL_PRIVATE_CANARY"));
            }
        }
    }
}

/// A CLI flag over a document-authored key encodes the flag's value: the
/// document's literal is replaced at the key the option declares.
#[test]
fn cli_flag_overrides_a_document_authored_key() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(&directory, "bench.yaml", BASE_CONFIG);
    let output = aiperf(&encode_args(&config, &["--concurrency", "8"]), &[]);
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["phases"][0]["concurrency"],
        serde_json::json!(8),
        "the encoded phases carry the CLI concurrency: {document}"
    );
    assert_eq!(
        document["spec"]["benchmark"]["phases"][0]["requests"],
        serde_json::json!(10),
        "the document-authored requests survive: {document}"
    );
}

/// Repro: an `AIPERF_*` overlay over a document-authored key
/// must be encoded into the CR; the cluster has no submitter environment to
/// re-apply it.
#[test]
fn environment_overlay_over_a_document_key_is_encoded() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000, streaming: true}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let output = aiperf(
        &encode_args(&config, &["--concurrency", "4"]),
        &[("AIPERF_ENDPOINT__STREAMING", "false")],
    );
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(false),
        "the env-authored streaming value must reach the CR: {document}"
    );
}

/// An `AIPERF_*` knob with no Config-v2 document key cannot ride an
/// AIPerfJob: the cluster has no submitter environment, and no CR key carries
/// the knob. The job leaf refuses it by name, exactly as the sweep leaf does,
/// instead of reporting an export difference the CR has no key to encode. The
/// decision reads the environment, not argv, so the refusal is a runtime
/// failure (exit 1), not a usage error.
#[test]
fn env_only_overlay_is_refused_by_name_on_the_job_leaf() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(&directory, "bench.yaml", BASE_CONFIG);
    // Control: the same config renders without the variable.
    rendered_cr(&aiperf(&encode_args(&config, &[]), &[]));
    let output = aiperf(&encode_args(&config, &[]), &[("AIPERF_DEV_MODE", "true")]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an env-only knob is a runtime failure on the job leaf; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    assert!(output.stdout.is_empty(), "no CR is emitted");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("AIPERF_DEV_MODE") && stderr.contains("no Config-v2 document key"),
        "the refusal names the variable and the reason: {stderr}"
    );
}

/// The job leaf's env-only refusal is value-based, not presence-based:
/// `AIPERF_DEV_MODE=false` is the field's own default, so it leaves the
/// resolved run identical instead of refusing a run the cluster reproduces
/// exactly. The encoder can retain the admitted singular `url` shorthand while
/// the config-only path normalizes it to `urls`; compare their exact targets
/// and every other CR field rather than requiring identical authoring shapes.
#[test]
fn cfg_neutral_env_only_overlay_is_accepted_on_the_job_leaf() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        &format!("{BASE_CONFIG}runtime: {{ui: 'none'}}\n"),
    );
    let mut control = rendered_cr(&aiperf(&encode_args(&config, &[]), &[]));
    let output = aiperf(&encode_args(&config, &[]), &[("AIPERF_DEV_MODE", "false")]);
    let mut encoded = rendered_cr(&output);
    for document in [&mut control, &mut encoded] {
        let endpoint = document["spec"]["benchmark"]["endpoint"]
            .as_object_mut()
            .expect("emitted endpoint");
        assert_ne!(endpoint.contains_key("url"), endpoint.contains_key("urls"));
        if let Some(url) = endpoint.remove("url") {
            endpoint.insert("urls".to_owned(), serde_json::json!([url]));
        }
        assert_eq!(
            endpoint["urls"],
            serde_json::json!(["http://llm.example.test:8000"])
        );
    }
    assert_eq!(
        encoded, control,
        "AIPERF_DEV_MODE=false must preserve the target and every other CR field"
    );
}

/// Deployment flags render beside the encoded benchmark, and
/// `--total-workers` authors `runtime.workers` and sizes
/// `connectionsPerWorker` from the largest phase concurrency.
#[test]
fn deployment_flags_render_and_total_workers_sizes_connections() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(&directory, "bench.yaml", BASE_CONFIG);
    let output = aiperf(
        &encode_args(
            &config,
            &[
                "--concurrency",
                "8",
                "--total-workers",
                "4",
                "--image-pull-policy",
                "never",
                "--ttl-seconds",
                "60",
                "--node-selector",
                "gpu=true",
                "--labels.team",
                "perf",
                "--queue-name",
                "queue",
            ],
        ),
        &[],
    );
    let document = rendered_cr(&output);
    let spec = &document["spec"];
    assert_eq!(spec["imagePullPolicy"], "Never");
    assert_eq!(spec["ttlSecondsAfterFinished"], 60);
    assert_eq!(spec["podTemplate"]["nodeSelector"]["gpu"], "true");
    assert_eq!(spec["podTemplate"]["labels"]["team"], "perf");
    assert_eq!(spec["scheduling"]["queueName"], "queue");
    assert_eq!(
        spec["benchmark"]["runtime"]["workers"],
        serde_json::json!(4),
        "--total-workers authors runtime.workers: {document}"
    );
    assert_eq!(
        spec["connectionsPerWorker"],
        serde_json::json!(2),
        "ceil(8 concurrency / 4 workers): {document}"
    );
}

/// An envelope-level `runtime:` in the document folds into the advertised
/// `benchmark.runtime` (the CRD declares no envelope `runtime`, so the
/// apiserver would prune it), and the `--total-workers` override lands there
/// too.
#[test]
fn total_workers_follows_an_envelope_runtime() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
runtime: {statsInterval: 30}
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let output = aiperf(&encode_args(&config, &["--total-workers", "4"]), &[]);
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["runtime"]["workers"],
        serde_json::json!(4),
        "the override lands in benchmark.runtime: {document}"
    );
    assert_eq!(
        document["spec"]["benchmark"]["runtime"]["statsInterval"],
        serde_json::json!(30),
        "the authored envelope runtime folds into benchmark.runtime: {document}"
    );
    assert!(
        document["spec"].get("runtime").is_none(),
        "no envelope runtime survives the fold (the CRD does not advertise it): {document}"
    );
}

/// A credential the CR could carry only as a redaction placeholder is
/// refused, naming its section.
#[test]
fn a_command_line_credential_is_refused() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(&directory, "bench.yaml", BASE_CONFIG);
    let output = aiperf(
        &encode_args(&config, &["--extra-inputs", "api_key:sk-secret"]),
        &[],
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "a credential the CR would redact must refuse; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("cannot carry the credential-bearing values in"),
        "the refusal names the credential transport: {stderr}"
    );
    assert!(
        !String::from_utf8_lossy(&output.stdout).contains("<redacted>"),
        "no CR with a redaction placeholder is emitted"
    );
}

/// An `AIPERF_*` overlay with no benchmark flag at all must still
/// route through the encoder — the cluster has no submitter environment.
#[test]
fn environment_overlay_alone_routes_through_the_encoder() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000, streaming: true}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let output = aiperf(
        &encode_args(&config, &[]),
        &[("AIPERF_ENDPOINT__STREAMING", "false")],
    );
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["streaming"],
        serde_json::json!(false),
        "the env-only overlay must reach the CR: {document}"
    );
}

/// An authored snake_case key whose value the
/// document-only baseline already produces is never rewritten by the
/// encoder — without normalization it would ride the CR as
/// `connection_reuse` and be pruned at admission (the CRD advertises
/// `connectionReuse`) while the reproduction check still passed.
#[test]
fn authored_snake_case_keys_encode_at_the_advertised_spelling() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000, connection_reuse: never}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let output = aiperf(&encode_args(&config, &["--concurrency", "8"]), &[]);
    let document = rendered_cr(&output);
    let endpoint = &document["spec"]["benchmark"]["endpoint"];
    assert_eq!(
        endpoint["connectionReuse"],
        serde_json::json!("never"),
        "the authored snake key encodes at the advertised spelling: {document}"
    );
    assert!(
        endpoint.get("connection_reuse").is_none(),
        "the unadvertised spelling must not ride the CR: {document}"
    );
}

/// The `--config`-only (non-encoded) path passes the authored document
/// through verbatim; its keys get the same advertised-spelling
/// normalization, or the same admission pruning drops them.
#[test]
fn non_encoded_document_keys_encode_at_the_advertised_spelling() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000, connection_reuse: never}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let output = aiperf(&encode_args(&config, &[]), &[]);
    let document = rendered_cr(&output);
    let endpoint = &document["spec"]["benchmark"]["endpoint"];
    assert_eq!(
        endpoint["connectionReuse"],
        serde_json::json!("never"),
        "the verbatim document's snake key is normalized: {document}"
    );
    assert!(
        endpoint.get("connection_reuse").is_none(),
        "the unadvertised spelling must not ride the CR: {document}"
    );
}

// The CRD structural schema of the AIPerfJob and its advertised-key rule live
// once in the `crd_advertised_keys` test-support module, shared with the CLI's
// own unit tests.
use crate::crd_advertised_keys::{assert_advertised_keys, job_crd_benchmark_schema};

/// Multi-word overrides land in the CRD-advertised
/// camelCase spelling (a snake_case write would be pruned at admission), and
/// the dual-placed runtime section's options encode at `benchmark.runtime`.
#[test]
fn multi_word_overrides_use_the_advertised_camel_spelling() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(&directory, "bench.yaml", BASE_CONFIG);
    let output = aiperf(
        &encode_args(
            &config,
            &[
                "--connection-reuse-strategy",
                "never",
                "--stats-interval",
                "15",
            ],
        ),
        &[],
    );
    let document = rendered_cr(&output);
    let benchmark = &document["spec"]["benchmark"];
    assert_eq!(
        benchmark["endpoint"]["connectionReuse"],
        serde_json::json!("never"),
        "the CLI value encodes at the advertised spelling: {document}"
    );
    assert_eq!(
        benchmark["runtime"]["statsInterval"],
        serde_json::json!(15.0),
        "the runtime option encodes at benchmark.runtime.statsInterval: {document}"
    );
    let schema = job_crd_benchmark_schema();
    assert_advertised_keys(&schema, benchmark, "benchmark");
}

/// The operator materializes with environment references
/// isolated, so the verification compiles must match it. On the encoded
/// path the submitter's resolved value ships as a literal (the isolated
/// baseline resolves the reference to its default, so the encoder writes
/// the expansion); a bare reference with no default fails the isolated
/// client-side validation just as it would fail the operator.
#[test]
fn environment_references_resolve_like_the_operator() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {urls: ["${KUBE_ENCODING_TEST_URL:http://default.test}"]}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    // Encoded path (a benchmark flag): the submitter's expansion ships as a
    // literal — the cluster never sees the submitter's environment.
    let output = aiperf(
        &encode_args(&config, &["--concurrency", "4"]),
        &[("KUBE_ENCODING_TEST_URL", "http://env.test:9000")],
    );
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["urls"][0],
        serde_json::json!("http://env.test:9000"),
        "the submitter-resolved URL ships as a literal: {document}"
    );
    // Config-only path: operator isolation resolves the authored default before
    // emission; the receiver consumes the same literal, not the submitter's env.
    let output = aiperf(
        &encode_args(&config, &[]),
        &[("KUBE_ENCODING_TEST_URL", "http://env.test:9000")],
    );
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["endpoint"]["urls"][0],
        serde_json::json!("http://default.test"),
        "the isolated default ships as a receiver-stable literal: {document}"
    );
}

/// A bare `${VAR}` (no default) is rejected by the operator's
/// isolated materialization; the client-side validation must fail fast with
/// the same contract instead of resolving it from the submitter's
/// environment and submitting a CR the operator then rejects.
#[test]
fn a_defaultless_environment_reference_fails_closed() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {urls: ["${KUBE_ENCODING_TEST_UNSET}"]}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let output = aiperf(
        &encode_args(&config, &[]),
        &[("KUBE_ENCODING_TEST_UNSET", "http://env-only.test")],
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "a defaultless reference must not validate against the submitter's environment"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("environment reference"),
        "the refusal names the isolated-reference contract: {stderr}"
    );
    assert!(
        !stderr.contains("http://env-only.test"),
        "the refusal never echoes the submitter's value: {stderr}"
    );
}

/// A document-literal credential on the non-encoded path is
/// refused without Secret-backed transport, and with it the CR carries only
/// the redaction placeholder — never the cleartext key.
#[test]
fn document_credentials_require_secret_transport() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(
        &directory,
        "bench.yaml",
        r#"schemaVersion: "2.0"
benchmark:
  model: nvidia/Llama-4
  endpoint: {url: http://llm.example.test:8000, apiKey: sk-secret-key}
  dataset: {prompts: {isl: 8, osl: 4}}
  phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    for overrides in [&[][..], &["--concurrency", "4"][..]] {
        let refused = aiperf(&encode_args(&config, overrides), &[]);
        assert_ne!(
            refused.status.code(),
            Some(0),
            "a cleartext credential without Secret transport must refuse"
        );
        let stderr = String::from_utf8_lossy(&refused.stderr);
        assert!(
            stderr.contains("Secret-backed pod env vars"),
            "the refusal names the Secret transport: {stderr}"
        );
        assert!(
            !stderr.contains("sk-secret-key")
                && !String::from_utf8_lossy(&refused.stdout).contains("sk-secret-key"),
            "the refusal never echoes the credential"
        );

        let mut options = overrides.to_vec();
        options.extend([
            "--env-from-secrets",
            "AIPERF_INJECTED_API_KEY=bench-secret/api-key",
        ]);
        let accepted = aiperf(&encode_args(&config, &options), &[]);
        let document = rendered_cr(&accepted);
        assert_eq!(
            document["spec"]["benchmark"]["endpoint"]["apiKey"],
            serde_json::json!("<redacted>"),
            "the CR carries only the placeholder: {document}"
        );
        let environment = document["spec"]["podTemplate"]["env"]
            .as_array()
            .expect("Secret-backed pod environment");
        let api_key = environment
            .iter()
            .find(|entry| entry["name"] == "AIPERF_INJECTED_API_KEY")
            .expect("independent API key transport");
        assert_eq!(
            api_key["valueFrom"]["secretKeyRef"],
            serde_json::json!({"name": "bench-secret", "key": "api-key"})
        );
        assert!(
            !String::from_utf8_lossy(&accepted.stdout).contains("sk-secret-key")
                && !String::from_utf8_lossy(&accepted.stderr).contains("sk-secret-key"),
            "the rendered manifest never prints the credential"
        );
    }
}

/// An encoded `--no-operator` invocation with credentials
/// cannot fill the redaction placeholders (direct mode has no Secret
/// transport), so it refuses instead of sending `<redacted>` to the pods.
#[test]
fn direct_mode_refuses_placeholder_credentials() {
    let directory = tempfile::tempdir().expect("create config directory");
    let config = write_config(&directory, "bench.yaml", BASE_CONFIG);
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--no-operator",
            "--name",
            "direct-refusal",
            "--config",
            &config,
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
            "--concurrency",
            "4",
            "--api-key",
            "sk-secret-key",
        ],
        &[],
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "direct mode with credentials must refuse; stdout: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("Secret-backed AIPERF_INJECTED_API_KEY"),
        "the refusal names the missing transport: {stderr}"
    );
    assert!(
        !stderr.contains("sk-secret-key")
            && !String::from_utf8_lossy(&output.stdout).contains("sk-secret-key"),
        "the refusal never echoes the credential"
    );
}

/// An AIPerfJob resource file contributes its Config-v2 authoring (extracted
/// to the system temp directory) and its deployment fields; a
/// CLI flag encodes on top, and nothing is written beside the user's file.
#[test]
fn aiperfjob_resource_config_extracts_authoring_without_littering() {
    let directory = tempfile::tempdir().expect("create CR directory");
    let config = write_config(
        &directory,
        "wrapped-job.yaml",
        r#"apiVersion: aiperf.nvidia.com/v1alpha1
kind: AIPerfJob
metadata: {name: authored-name}
spec:
  image: registry.authored.example/aiperf:old
  schemaVersion: "2.0"
  benchmark:
    model: nvidia/Llama-4
    endpoint: {url: http://llm.example.test:8000}
    dataset: {prompts: {isl: 8, osl: 4}}
    phases: {type: concurrency, requests: 10, concurrency: 1}
"#,
    );
    let before: Vec<_> = fs::read_dir(directory.path())
        .expect("list CR directory")
        .map(|entry| entry.expect("directory entry").file_name())
        .collect();
    let output = aiperf(&encode_args(&config, &["--concurrency", "8"]), &[]);
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["benchmark"]["phases"][0]["concurrency"],
        serde_json::json!(8),
        "the CLI concurrency encodes over the CR's authoring: {document}"
    );
    assert_eq!(document["spec"]["image"], "registry.example/aiperf:latest");
    let after: Vec<_> = fs::read_dir(directory.path())
        .expect("list CR directory")
        .map(|entry| entry.expect("directory entry").file_name())
        .collect();
    assert_eq!(
        before, after,
        "no extraction leftovers beside the user's file"
    );
}

/// A hand-authored AIPerfJob CR's snake_case envelope keys decode through the
/// oracle's `populate_by_name` aliasing and canonicalize to the CRD-advertised
/// camelCase spelling at preview AND on the real submit path (the oracle's
/// `validate_job_spec` canonicalizes the same way on submission;
/// `kubernetes-contracts`' `lax` module records the measured parity — a native
/// admission boundary narrower than the oracle is the forbidden divergence
/// direction there). Keys the contract does not advertise in ANY spelling stay
/// refused (`deny_unknown_fields`, the oracle's extra="forbid"), before any
/// cluster contact.
#[test]
fn cr_envelope_key_spellings_canonicalize_unknown_keys_refused() {
    // The benchmark body is the pinned oracle's documented example shape
    // plus the natively required
    // spec.schemaVersion; only the envelope-key spelling differs between
    // the fixtures.
    const CR_BODY: &str = "    models:\n      - \"mock-model\"\n    endpoint:\n      urls:\n        - \"http://127.0.0.1:9\"\n    datasets:\n      - name: main\n        type: synthetic\n        entries: 10\n        prompts:\n          isl: {mean: 16, stddev: 0}\n          osl: {mean: 8, stddev: 0}\n    phases:\n      - name: profiling\n        kind: profiling\n        type: concurrency\n        concurrency: 1\n        requests: 2\n";
    let build = |ttl_line: &str| {
        format!(
            "apiVersion: aiperf.nvidia.com/v1alpha1\nkind: AIPerfJob\nmetadata:\n  name: snake-case-probe\nspec:\n  schemaVersion: \"2.0\"\n  {ttl_line}\n  benchmark:\n{CR_BODY}"
        )
    };
    let directory = tempfile::tempdir().unwrap();
    let snake = write_config(
        &directory,
        "cr-snake.yaml",
        &build("ttl_seconds_after_finished: 3600"),
    );
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--config",
            &snake,
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ],
        &[],
    );
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["ttlSecondsAfterFinished"],
        serde_json::json!(3600),
        "the snake_case spelling canonicalizes to the advertised key: {document}"
    );
    assert!(
        document["spec"].get("ttl_seconds_after_finished").is_none(),
        "the authored snake_case spelling does not ride the rendered CR: {document}"
    );

    // A key the contract does not advertise in any spelling stays refused,
    // and the refusal names the authored key.
    let unknown = write_config(
        &directory,
        "cr-unknown.yaml",
        &build("not_a_real_spec_field: 1"),
    );
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--config",
            &unknown,
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ],
        &[],
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "an unadvertised CR envelope key must be refused: {}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("not_a_real_spec_field") && stderr.contains("unknown field"),
        "the refusal names the authored key: {stderr}"
    );

    let camel = write_config(
        &directory,
        "cr-camel.yaml",
        &build("ttlSecondsAfterFinished: 3600"),
    );
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--config",
            &camel,
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ],
        &[],
    );
    let document = rendered_cr(&output);
    assert_eq!(
        document["spec"]["ttlSecondsAfterFinished"],
        serde_json::json!(3600),
        "the canonical camelCase key renders on the preview"
    );

    // The real submit path (no --manifest-dry-run). BOTH submit invocations
    // are isolated from ambient cluster authority: an explicit kubeconfig
    // pointing at a dead loopback endpoint, so no environment credentials
    // can carry the call into a real apiserver.
    let isolated_kubeconfig = write_config(
        &directory,
        "kubeconfig-isolated.yaml",
        "apiVersion: v1\nkind: Config\nclusters:\n- name: isolated\n  cluster:\n    server: http://127.0.0.1:9\ncontexts:\n- name: isolated\n  context:\n    cluster: isolated\n    user: isolated\ncurrent-context: isolated\nusers:\n- name: isolated\n  user:\n    token: isolated\n",
    );

    // The snake_case envelope decodes through the same alias parity on the
    // submit path, so the flow reaches cluster contact — against the
    // isolated kubeconfig that fails as a connection refusal to the dead
    // loopback endpoint, the SPECIFIC post-decode failure, never a contract
    // refusal.
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--operator",
            "--config",
            &snake,
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
            "--kubeconfig",
            &isolated_kubeconfig,
        ],
        &[],
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "the isolated kubeconfig points nowhere"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("unknown field"),
        "the snake_case spelling passes the decode on submit: {stderr}"
    );
    assert!(
        stderr.contains("127.0.0.1:9")
            || stderr.contains("error sending request")
            || stderr.contains("Connection refused")
            || stderr.contains("client error (Connect)"),
        "the failure is the isolated cluster contact, not anything else: {stderr}"
    );

    // Camel-case positive control on the submit path: the strict decode
    // passes and the flow reaches cluster contact — against the isolated
    // kubeconfig that fails as a connection refusal to the dead loopback
    // endpoint, the SPECIFIC post-decode failure, never a contract refusal.
    let output = aiperf(
        &[
            "kube",
            "profile",
            "--operator",
            "--config",
            &camel,
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
            "--kubeconfig",
            &isolated_kubeconfig,
        ],
        &[],
    );
    assert_ne!(
        output.status.code(),
        Some(0),
        "the isolated kubeconfig points nowhere"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("unknown field"),
        "camelCase CR must pass the strict decode on submit: {stderr}"
    );
    assert!(
        stderr.contains("127.0.0.1:9")
            || stderr.contains("error sending request")
            || stderr.contains("Connection refused")
            || stderr.contains("client error (Connect)"),
        "the failure is the isolated cluster contact, not anything else: {stderr}"
    );
}

/// A config-less Kubernetes benchmark leaf reaches the CLI-only orphan
/// advisories too: `project_kube_benchmark` compiles through
/// `compile_profile_inner`, which warns about valid-but-inert sweep flags. That
/// leaf submits one AIPerfJob and refuses a search or a multi-run
/// (`project_kube_benchmark`), so its remedies must name `aiperf kube sweep`
/// rather than the companion flag or config block the `profile` remedy names —
/// following that advice here can only reach a refusal from the same command.
///
/// Each remedy must also be actionable *at* `aiperf kube sweep`: that leaf
/// accepts the convergence flags and a file `sweep:` block, but has no
/// `--search-sla`/`--search-sla-tier` flag and refuses `--search-recipe`, so a
/// search filter or a recipe is only reachable through the config file.
///
/// A tier declaration carries two tiers here because a single one is refused
/// before any advisory runs (`parse_search_tiers` requires 2–10), and the
/// headline verb follows the count of named flags, so each row pins the whole
/// clause rather than a singular substring.
#[test]
fn config_less_orphan_advisories_name_the_kube_sweep_leaf() {
    for (flags, headline, refused, actionable) in [
        (
            vec!["--search-sla", "request_latency:p99:lt:100"],
            "--search-sla has no effect",
            "refuses a search",
            // `kube sweep` has no `--search-sla`; the filter rides the config.
            "set sweep.slaFilters",
        ),
        (
            vec![
                "--search-sla-tier",
                "fast:request_latency:p99:lt:100",
                "--search-sla-tier",
                "slow:request_latency:p99:lt:200",
            ],
            "--search-sla-tier has no effect",
            "refuses a search",
            "sweep.slaTiers in an adaptive_search block",
        ),
        (
            vec!["--convergence-stat", "p99"],
            "--convergence-stat has no effect",
            "refuses a multi-run",
            // `kube sweep` accepts the convergence flags themselves.
            "it accepts --convergence-metric, --convergence-mode, --convergence-stat",
        ),
        (
            vec!["--concurrency-min", "1", "--concurrency-max", "4"],
            // Two named inputs take the plural verb, in the helper's order.
            "--concurrency-max, --concurrency-min have no effect",
            "refuses a search",
            // `kube sweep` refuses `--search-recipe` too; the sweep is the file.
            "Declare the sweep the recipe defines in the config file's `sweep:` block",
        ),
    ] {
        let state = tempfile::tempdir().expect("create kube state directory");
        let state_path = state.path().join("last_kube_benchmark.json");
        let mut args = vec![
            "kube",
            "profile",
            "--manifest-dry-run",
            "--operator",
            "--name",
            "orphan-preview",
            "--model",
            "test/model",
            "--url",
            "http://endpoint.invalid:8000",
            "--image",
            "registry.example/aiperf:latest",
            "-n",
            "bench-ns",
        ];
        args.extend(flags.iter().copied());
        let state_env = state_path.to_str().expect("state path is UTF-8");
        let output = aiperf(&args, &[("AIPERF_LAST_KUBE_BENCHMARK_PATH", state_env)]);
        // The advisory is a diagnostic, not a refusal: the preview still
        // renders its CR.
        assert_eq!(
            output.status.code(),
            Some(0),
            "{flags:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(headline), "{flags:?}: {stderr}");
        assert!(stderr.contains("aiperf kube sweep"), "{flags:?}: {stderr}");
        assert!(stderr.contains(refused), "{flags:?}: {stderr}");
        assert!(stderr.contains(actionable), "{flags:?}: {stderr}");
        // The `profile`-only remedies name a companion flag that this same leaf
        // refuses; the kube remedy must not send the user to `--search-space`
        // or `--search-recipe` on *this* invocation.
        assert!(
            !stderr.contains("Pass --search-recipe, or sweep with list-valued flags"),
            "{flags:?}: {stderr}"
        );
        assert!(
            !stderr.contains("set multi_run.convergence in a config file"),
            "{flags:?}: {stderr}"
        );
    }
}

/// The `--config` refusal that shares those flag lists is scoped to the
/// compiling surface too: it is reached through `kube profile` and
/// `kube generate`, which refuse the search, recipe, and multi-run their
/// companion-flag remedies name. Following such a remedy would dead-end in
/// `project_kube_benchmark`'s "use `aiperf kube sweep`" refusal from the same
/// command, so the remedy must name that leaf directly.
#[test]
fn kube_config_refusal_names_the_kube_sweep_leaf() {
    let directory = tempfile::tempdir().unwrap();
    let config = write_config(&directory, "refusal-config.yaml", BASE_CONFIG);
    for (extra, named, forbidden) in [
        (
            vec!["--concurrency-min", "1", "--concurrency-max", "4"],
            "is an input to a search recipe, which a Kubernetes benchmark leaf refuses",
            "requires --search-recipe",
        ),
        (
            vec!["--convergence-stat", "p99"],
            "is a convergence detail",
            "requires --convergence-metric or a multi_run.convergence block",
        ),
        (
            vec!["--search-sla", "request_latency:p99:lt:100"],
            "sweep.slaFilters in the config file and run `aiperf kube sweep`",
            "set sweep.sla_filters",
        ),
    ] {
        let mut args = encode_args(&config, &[]);
        args.extend(extra.iter().copied());
        let output = aiperf(&args, &[]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(1), "{extra:?}: {stderr}");
        assert!(
            stderr.contains("Sweep flags passed with --config cannot take effect:"),
            "{extra:?}: {stderr}"
        );
        assert!(stderr.contains("aiperf kube sweep"), "{extra:?}: {stderr}");
        assert!(stderr.contains(named), "{extra:?}: {stderr}");
        assert!(!stderr.contains(forbidden), "{extra:?}: {stderr}");
        // A refusal renders no CR.
        assert!(
            !String::from_utf8_lossy(&output.stdout).contains("apiVersion"),
            "{extra:?}: {}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}
