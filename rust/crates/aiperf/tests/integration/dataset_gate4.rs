// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Product-boundary coverage for dataset admission and loading.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::{Value, json};

fn config(dataset: Value, artifacts: &Path) -> Value {
    json!({"schemaVersion":"2.0", "benchmark":{
        "model":"m", "endpoint":{"type":"chat", "url":"http://127.0.0.1:1"},
        "dataset":dataset, "phases":{"type":"concurrency", "requests":3, "concurrency":1},
        "artifacts":{"dir":artifacts}
    }})
}

fn profile(path: &Path, artifacts: &Path) -> Command {
    let mut command = Command::new(crate::dry_run_common::binary());
    command
        .args([
            "profile",
            "--model",
            "m",
            "--url",
            "http://127.0.0.1:1",
            "--endpoint-type",
            "chat",
            "--input-file",
        ])
        .arg(path)
        .args([
            "--dry-run",
            "--request-count",
            "2",
            "--workers-max",
            "1",
            "--tokenizer",
            "cl100k_base",
            "--export-level",
            "raw",
            "--ui",
            "none",
            "--artifact-dir",
        ])
        .arg(artifacts)
        .env("AIPERF_DATASET_MAX_DECODED_BYTES", "8589934592")
        .env("AIPERF_DATASET_MAX_TRACE_HEADER_BYTES", "1048576");
    command
}

fn diagnostic(output: &Output) -> String {
    format!(
        "stdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn empty_inline_named_pool_is_rejected_by_validate_and_profile() {
    for yaml in [false, true] {
        for (backend, format) in ["python", "rust"].into_iter().flat_map(|backend| {
            ["random_pool", "random-pool", "RANDOM_POOL"].map(|format| (backend, format))
        }) {
            let dir = tempfile::tempdir().unwrap();
            let artifact_dir = dir.path().join("artifacts");
            let value = config(
                json!({"type":"file", "format":format, "entries":3,
                "records":{"z_pool":[], "a_pool":[{"text":"a1"},{"text":"a2"}]}}),
                &artifact_dir,
            );
            let path = dir
                .path()
                .join(if yaml { "config.yaml" } else { "config.json" });
            let source = if yaml {
                serde_yaml::to_string(&value).unwrap()
            } else {
                value.to_string()
            };
            std::fs::write(&path, source).unwrap();
            for validate in [true, false] {
                let mut command = Command::new(crate::dry_run_common::binary());
                if validate {
                    command.args(["config", "validate"]).arg(&path);
                } else {
                    command.args(["profile", "--config"]).arg(&path).args([
                        "--dry-run",
                        "--workers-max",
                        "1",
                        "--tokenizer",
                        "cl100k_base",
                        "--ui",
                        "none",
                    ]);
                }
                let output = command.env("AIPERF_RNG_BACKEND", backend).output().unwrap();
                let text = diagnostic(&output);
                assert_eq!(
                    output.status.code(),
                    Some(1),
                    "yaml={yaml} backend={backend} format={format}: {text}"
                );
                assert!(text.contains("z_pool") && text.contains("empty"), "{text}");
                assert!(!text.contains("panic"), "{text}");
                assert!(
                    !artifact_dir.join("profile_export_raw.jsonl").exists(),
                    "invalid pool dispatched requests"
                );
            }
        }
    }
}

#[test]
fn normalized_inline_pool_formats_keep_nonempty_controls() {
    for backend in ["python", "rust"] {
        for format in ["random-pool", "RANDOM_POOL"] {
            let dir = tempfile::tempdir().unwrap();
            let artifacts = dir.path().join("artifacts");
            let value = config(
                json!({"type":"file", "format":format, "entries":3,
                "records":{"a_pool":[{"text":"hello"}]}}),
                &artifacts,
            );
            let path = dir.path().join("config.json");
            std::fs::write(&path, value.to_string()).unwrap();
            let output = Command::new(crate::dry_run_common::binary())
                .args(["config", "validate"])
                .arg(&path)
                .env("AIPERF_RNG_BACKEND", backend)
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", diagnostic(&output));
            let output = Command::new(crate::dry_run_common::binary())
                .args(["profile", "--config"])
                .arg(&path)
                .args([
                    "--dry-run",
                    "--workers-max",
                    "1",
                    "--tokenizer",
                    "cl100k_base",
                    "--export-level",
                    "raw",
                    "--ui",
                    "none",
                ])
                .env("AIPERF_RNG_BACKEND", backend)
                .output()
                .unwrap();
            assert!(output.status.success(), "{}", diagnostic(&output));
            let rows = crate::dry_run_common::Artifacts { dir: artifacts }.raw_jsonl();
            assert_eq!(rows.len(), 3);
            for row in rows {
                assert!(
                    row["payload"]["messages"][0]["content"]
                        .to_string()
                        .contains("hello")
                );
            }
        }
    }
}

#[test]
fn empty_directory_pool_files_keep_clean_native_handling() {
    for blank in ["", "\n  \n"] {
        for explicit in [false, true] {
            for backend in ["python", "rust"] {
                let dir = tempfile::tempdir().unwrap();
                let pools = dir.path().join("pools");
                std::fs::create_dir(&pools).unwrap();
                std::fs::write(pools.join("a_empty.jsonl"), blank).unwrap();
                std::fs::write(pools.join("b_valid.jsonl"), "{\"text\":\"hello\"}\n").unwrap();
                let artifacts = dir.path().join("artifacts");
                let mut command = profile(&pools, &artifacts);
                if explicit {
                    command.args(["--custom-dataset-type", "random_pool"]);
                }
                let output = command.env("AIPERF_RNG_BACKEND", backend).output().unwrap();
                assert!(output.status.success(), "{}", diagnostic(&output));
                let rows = crate::dry_run_common::Artifacts { dir: artifacts }.raw_jsonl();
                assert_eq!(rows.len(), 2);
                for row in rows {
                    assert!(
                        row["payload"]["messages"][0]["content"]
                            .to_string()
                            .contains("hello")
                    );
                }
            }
        }
    }
}

#[test]
fn fixed_schedule_header_errors_name_the_variable_on_explicit_and_detected_paths() {
    for explicit in [false, true] {
        for limit in ["abc", "0", "1"] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("trace.jsonl");
            std::fs::write(
                &path,
                "{\"session_id\":\"g0\",\"timestamp\":0,\"text\":\"hello\"}\n",
            )
            .unwrap();
            let artifacts = dir.path().join("artifacts");
            let mut command = profile(&path, &artifacts);
            command
                .arg("--fixed-schedule")
                .env("AIPERF_DATASET_MAX_TRACE_HEADER_BYTES", limit);
            if explicit {
                command.args(["--custom-dataset-type", "single_turn"]);
            }
            let output = command.output().unwrap();
            let text = diagnostic(&output);
            assert_eq!(output.status.code(), Some(1), "{text}");
            assert!(
                text.contains("AIPERF_DATASET_MAX_TRACE_HEADER_BYTES"),
                "explicit={explicit} limit={limit}: {text}"
            );
            assert!(!text.contains("has no timing data"), "{text}");
            assert!(!artifacts.join("profile_export_raw.jsonl").exists());
        }
    }
}

fn gzip(bytes: &[u8]) -> Vec<u8> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(bytes).unwrap();
    encoder.finish().unwrap()
}

#[test]
fn legal_gzip_padding_and_long_filename_reach_raw_requests() {
    for long_name in [false, true] {
        for explicit in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut bytes = gzip(b"{\"session_id\":\"g0\",\"text\":\"hello\"}\n{\"session_id\":\"g1\",\"text\":\"world\"}\n");
            if long_name {
                bytes[3] |= 8;
                let mut header = bytes[..10].to_vec();
                header.extend(std::iter::repeat_n(b'n', 70_000));
                header.push(0);
                header.extend_from_slice(&bytes[10..]);
                bytes = header;
            }
            bytes.extend_from_slice(&[0; 16]);
            let path = dir.path().join("input.jsonl.gz");
            std::fs::write(&path, bytes).unwrap();
            let artifacts = dir.path().join("artifacts");
            let mut command = profile(&path, &artifacts);
            if explicit {
                command.args(["--custom-dataset-type", "single_turn"]);
            }
            let output = command.output().unwrap();
            assert!(
                output.status.success(),
                "long_name={long_name} explicit={explicit}: {}",
                diagnostic(&output)
            );
            let rows = crate::dry_run_common::Artifacts { dir: artifacts }.raw_jsonl();
            assert_eq!(rows.len(), 2);
            let mut contents: Vec<_> = rows
                .iter()
                .map(|row| row["payload"]["messages"][0]["content"].as_str().unwrap())
                .collect();
            contents.sort_unstable();
            assert_eq!(contents, ["hello", "world"]);
        }
    }
}

#[test]
fn legal_gzip_long_filename_without_padding_reaches_requests() {
    let dir = tempfile::tempdir().unwrap();
    let mut bytes = gzip(
        b"{\"session_id\":\"g0\",\"text\":\"hello\"}\n{\"session_id\":\"g1\",\"text\":\"world\"}\n",
    );
    bytes[3] |= 8;
    bytes.splice(
        10..10,
        std::iter::repeat_n(b'n', 70_000).chain(std::iter::once(0)),
    );
    let path = dir.path().join("input.jsonl.gz");
    std::fs::write(&path, bytes).unwrap();
    let artifacts = dir.path().join("artifacts");
    let output = profile(&path, &artifacts)
        .args(["--custom-dataset-type", "single_turn"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", diagnostic(&output));
    assert_eq!(
        crate::dry_run_common::Artifacts { dir: artifacts }
            .raw_jsonl()
            .len(),
        2
    );
}

#[cfg(unix)]
#[test]
fn non_unicode_dataset_bounds_are_hard_errors() {
    use std::os::unix::ffi::OsStringExt;

    for variable in [
        "AIPERF_DATASET_MAX_DECODED_BYTES",
        "AIPERF_DATASET_MAX_TRACE_HEADER_BYTES",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("trace.jsonl.gz");
        std::fs::write(
            &path,
            gzip(b"{\"session_id\":\"g0\",\"timestamp\":0,\"text\":\"hello\"}\n"),
        )
        .unwrap();
        let artifacts = dir.path().join("artifacts");
        let output = profile(&path, &artifacts)
            .args(["--custom-dataset-type", "single_turn", "--fixed-schedule"])
            .env(variable, std::ffi::OsString::from_vec(vec![0xff]))
            .output()
            .unwrap();
        let text = diagnostic(&output);
        assert_eq!(output.status.code(), Some(1), "{text}");
        assert!(
            text.contains(variable) && text.contains("non-Unicode"),
            "{text}"
        );
        assert!(!artifacts.join("profile_export_raw.jsonl").exists());
    }
}
