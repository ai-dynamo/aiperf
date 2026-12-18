// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Omitted-format paths may be symlinked or become available only in the consumer.

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

fn binary() -> &'static str {
    crate::native_executable::binary(env!("CARGO_BIN_EXE_aiperf"))
}

fn config(path: &Path, source: &Path) {
    fs::write(path, format!(
        "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {{url: \"127.0.0.1:9\", type: chat}}\n  tokenizer: {{name: builtin}}\n  transport: {{type: dry_run, clock: sim, ttft_ms: 5, itl_ms: 1}}\n  dataset: {{type: file, path: {}}}\n  phases: {{type: concurrency, concurrency: 1, requests: 1}}\n",
        source.display(),
    )).unwrap();
}

fn validate(path: &Path) {
    let output = Command::new(binary())
        .args(["config", "validate"])
        .arg(path)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn graph_autodetection_config_validation_defers_absent_paths() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.yaml");
    config(&path, &dir.path().join("not-local-yet.jsonl"));
    validate(&path);
}

#[cfg(unix)]
#[test]
fn graph_autodetection_untyped_symlinks_validate_and_execute() {
    use std::os::unix::fs::symlink;
    let dir = tempfile::tempdir().unwrap();
    let regular = dir.path().join("regular.jsonl");
    fs::write(&regular, "{\"text\":\"symlink input\"}\n").unwrap();
    let relative = dir.path().join("relative.jsonl");
    symlink("regular.jsonl", &relative).unwrap();
    let snapshot = dir.path().join("hf/snapshots/revision");
    fs::create_dir_all(&snapshot).unwrap();
    let absolute = snapshot.join("train.jsonl");
    symlink(&regular, &absolute).unwrap();
    let dag = dir.path().join("dag.jsonl");
    fs::write(&dag, "{\"session_id\":\"linked-dag\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"linked graph\"}],\"max_tokens\":4}]}\n").unwrap();
    let linked_dag = dir.path().join("dag-link.jsonl");
    symlink(&dag, &linked_dag).unwrap();
    for (index, source) in [&regular, &relative, &absolute, &linked_dag]
        .into_iter()
        .enumerate()
    {
        let path = dir.path().join(format!("config-{index}.yaml"));
        config(&path, source);
        validate(&path);
        let artifacts = dir.path().join(format!("output-{index}"));
        let output = Command::new(binary())
            .args(["profile", "-f"])
            .arg(&path)
            .arg("--artifact-dir")
            .arg(&artifacts)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        let rows = fs::read_to_string(artifacts.join("profile_export.jsonl")).unwrap();
        let rows: Vec<serde_json::Value> = rows
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert_eq!(rows.len(), 1, "{source:?}");
        assert!(rows[0]["error"].is_null(), "{:?}", rows[0]);
    }
}

#[test]
fn graph_autodetection_pvc_only_untyped_job_materializes_without_local_source() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("pvc-only/prompts.jsonl");
    let job = serde_json::json!({
        "apiVersion":"aiperf.nvidia.com/v1alpha1", "kind":"AIPerfJob",
        "metadata":{"name":"example", "namespace":"bench", "uid":"job-uid", "generation":1},
        "spec":{"image":"aiperf:test", "schemaVersion":"2.0", "benchmark":{
            "model":"m", "endpoint":{"url":"http://127.0.0.1:9"},
            "dataset":{"type":"file", "path":source},
            "phases":{"type":"concurrency", "concurrency":1, "requests":1}
        }}
    });
    let mut child = Command::new(binary())
        .arg("--kube-materialize-job")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(job.to_string().as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let run: serde_json::Value =
        serde_json::from_str(response["runConfig"].as_str().unwrap()).unwrap();
    assert!(run.to_string().contains(source.to_str().unwrap()), "{run}");
    assert!(!source.exists());
}
