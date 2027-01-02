// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Planning goldens for every built-in plugin the native registry composes.
//!
//! Canonical planning resolves endpoints and dataset formats from typed
//! registries and the accuracy benchmark list from linked plugin descriptors.
//! These cases compile whole profiles through the native profile compiler and
//! pin, byte for byte, what planning produces for each built-in: the prepared
//! request (as a digest of its normalized JSON), the console title, the
//! dataset-format resolution with the Parquet and fixed-schedule gates, the
//! accuracy benchmark list and order, and the `--dry-run-clock` acceptance.
//! They live in the binary package because the expected inventory is read
//! from the runtime registry, which `aiperf_workloads::resolve::options` must not depend on.

use std::fmt::Write as _;

use serde_json::Value;
use sha2::{Digest as _, Sha256};

use super::{compile_profile_argv, native_profile_registry, on_profile_compilation_stack};

const GOLDEN_PATH: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/goldens/planning_catalog.txt"
);

/// Placeholder for the per-run temporary directory in recorded outputs.
const TMP: &str = "<TMP>";

/// Placeholder for the repository checkout in recorded outputs: planning
/// resolves some paths against the source tree, which differs per checkout.
const REPO: &str = "<REPO>";

/// The repository root of this checkout (this crate is two levels down).
fn repo_root() -> String {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("repository root above crates/aiperf")
        .to_string_lossy()
        .into_owned()
}

/// Request members whose value is minted per compilation (a random run
/// identity) or read from the test process (its argv); they are blanked so
/// the digest pins only what planning resolves.
const VOLATILE_KEYS: &[&str] = &["benchmark_id", "cli_command"];

fn normalize(value: &mut Value, tmp: &str) {
    match value {
        Value::String(text) => {
            if text.contains(tmp) {
                *text = text.replace(tmp, TMP);
            }
            let repo = repo_root();
            if text.contains(&repo) {
                *text = text.replace(&repo, REPO);
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| normalize(item, tmp)),
        Value::Object(members) => {
            for (key, member) in members.iter_mut() {
                if VOLATILE_KEYS.contains(&key.as_str()) {
                    *member = Value::Null;
                } else {
                    normalize(member, tmp);
                }
            }
        }
        _ => {}
    }
}

fn find_member<'a>(value: &'a Value, key: &str) -> Option<&'a Value> {
    match value {
        Value::Object(members) => members
            .get(key)
            .or_else(|| members.values().find_map(|member| find_member(member, key))),
        Value::Array(items) => items.iter().find_map(|item| find_member(item, key)),
        _ => None,
    }
}

/// One compiled case: the console title and the normalized request digest,
/// or the normalized error chain.
fn outcome(argv: Vec<String>, tmp: &str) -> String {
    let result = on_profile_compilation_stack(move || {
        compile_profile_argv(&argv).and_then(|compiled| compiled.request())
    });
    match result {
        Ok(mut request) => {
            normalize(&mut request, tmp);
            let title = find_member(&request, "console_txt")
                .and_then(|console| console.get("title"))
                .and_then(Value::as_str)
                .unwrap_or("<none>")
                .to_owned();
            let formats = find_member(&request, "datasets")
                .and_then(Value::as_array)
                .map(|datasets| {
                    datasets
                        .iter()
                        .map(|dataset| {
                            dataset
                                .get("format")
                                .and_then(Value::as_str)
                                .unwrap_or("<unset>")
                                .to_owned()
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                })
                .unwrap_or_default();
            let bytes = serde_json::to_vec(&request).expect("serialize normalized request");
            let digest = Sha256::digest(&bytes)
                .iter()
                .fold(String::new(), |mut hex, byte| {
                    let _ = write!(hex, "{byte:02x}");
                    hex
                });
            format!("ok title={title:?} formats={formats:?} plan={digest}")
        }
        Err(error) => {
            let rendered = format!("{error:#}").replace(tmp, TMP);
            format!("error={rendered:?}")
        }
    }
}

fn argv(values: &[&str]) -> Vec<String> {
    values.iter().map(|value| (*value).to_owned()).collect()
}

const BASE: &[&str] = &["--model", "mock-model", "--url", "http://localhost:8000"];

fn with_base(extra: &[&str]) -> Vec<String> {
    let mut values = argv(BASE);
    values.extend(argv(extra));
    values
}

/// A Config-v2 document selecting an unregistered file format on `path`.
fn unknown_format_source(path: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: http://localhost:8000, type: chat}}\n  dataset: {{type: file, path: {path:?}, format: not_a_format}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n"
    )
}

fn render_goldens() -> String {
    let registry = native_profile_registry().expect("compose the native registry");
    let directory = tempfile::tempdir().expect("tempdir");
    let tmp = directory.path().display().to_string();
    let jsonl = directory.path().join("rows.jsonl");
    std::fs::write(
        &jsonl,
        "{\"text\": \"hello\", \"timestamp\": 0, \"input_length\": 8, \"output_length\": 4}\n",
    )
    .expect("write jsonl input");
    let parquet = directory.path().join("rows.parquet");
    std::fs::write(&parquet, b"PAR1").expect("write parquet input");
    let jsonl = jsonl.display().to_string();
    let parquet = parquet.display().to_string();

    let mut out = String::new();

    let mut endpoints = registry
        .endpoints()
        .descriptors()
        // Feature-selected extension fixtures have their own retention tests;
        // this catalog pins the shipped built-ins under every feature set.
        .filter(|descriptor| !descriptor.test_only)
        .map(|descriptor| descriptor.id)
        .collect::<Vec<_>>();
    endpoints.sort_unstable();
    for id in endpoints {
        let result = outcome(with_base(&["--endpoint-type", id]), &tmp);
        writeln!(out, "endpoint {id}: {result}").unwrap();
    }

    let benchmarks =
        aiperf_workloads::resolve::options::canonical_options::accuracy::available_accuracy_benchmarks();
    writeln!(out, "accuracy list: {}", benchmarks.join(", ")).unwrap();
    for benchmark in &benchmarks {
        let result = outcome(with_base(&["--accuracy-benchmark", benchmark]), &tmp);
        writeln!(out, "accuracy {benchmark}: {result}").unwrap();
    }

    let mut formats = registry
        .dataset_formats()
        .names()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    formats.sort_unstable();
    let auto = String::new();
    for format in std::iter::once(&auto).chain(formats.iter()) {
        let label = if format.is_empty() { "<auto>" } else { format };
        let typed = |path: &str, extra: &[&str]| {
            let mut values = with_base(&["--input-file", path]);
            if !format.is_empty() {
                values.extend(argv(&["--custom-dataset-type", format]));
            }
            values.extend(argv(extra));
            values
        };
        let file = outcome(typed(&jsonl, &[]), &tmp);
        writeln!(out, "format {label} file: {file}").unwrap();
        let fixed = outcome(typed(&jsonl, &["--fixed-schedule"]), &tmp);
        writeln!(out, "format {label} fixed-schedule: {fixed}").unwrap();
        let parquet = outcome(typed(&parquet, &[]), &tmp);
        writeln!(out, "format {label} parquet: {parquet}").unwrap();
    }

    let unknown =
        match super::resolved_source_with_env_values(&unknown_format_source(&parquet), &[]) {
            Ok(_) => "ok".to_owned(),
            Err(error) => format!("error={:?}", format!("{error:#}").replace(&tmp, TMP)),
        };
    writeln!(out, "format not_a_format parquet (yaml): {unknown}").unwrap();

    for clock in ["sim", "real", "bogus", "Sim", "REAL", ""] {
        let result = outcome(with_base(&["--dry-run", "--dry-run-clock", clock]), &tmp);
        writeln!(out, "dry-run-clock {clock:?}: {result}").unwrap();
    }
    out
}

/// Every built-in endpoint, accuracy benchmark and dataset format the native
/// registry composes plans exactly as recorded. On a mismatch the actual
/// rendering is written beside the temporary directory and named in the
/// failure, so a reviewed change can replace the golden file wholesale.
#[test]
fn canonical_plan_matches_runtime_registry_for_every_builtin() {
    let actual = render_goldens();
    let expected = std::fs::read_to_string(GOLDEN_PATH).expect("read planning golden");
    if actual != expected {
        let dump = std::env::temp_dir().join("aiperf-planning-catalog.actual.txt");
        std::fs::write(&dump, &actual).expect("write actual planning rendering");
        panic!(
            "planning outputs drifted from {GOLDEN_PATH}; actual rendering in {}",
            dump.display()
        );
    }
}

/// An unknown format on a Parquet input is left to the registry's
/// unknown-format diagnostic rather than claimed by the Parquet gate.
#[test]
fn an_unknown_format_is_left_to_the_unknown_format_diagnostic() {
    let directory = tempfile::tempdir().expect("tempdir");
    let path = directory.path().join("rows.parquet");
    std::fs::write(&path, b"PAR1").expect("write parquet input");
    let path = path.display().to_string();
    let error = super::resolved_source_with_env_values(&unknown_format_source(&path), &[])
        .expect_err("an unregistered format must fail");
    let rendered = format!("{error:#}");
    assert!(
        rendered.contains("dataset_format.selected.v1"),
        "the unknown-format diagnostic must report; got: {rendered}"
    );
    assert!(
        !rendered.contains("does not read parquet files"),
        "the Parquet gate must not claim an unknown format: {rendered}"
    );
}
