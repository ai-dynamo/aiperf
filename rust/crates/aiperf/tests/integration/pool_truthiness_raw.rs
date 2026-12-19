// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline random-pool collision semantics at the native raw-output boundary.

use std::process::Command;

use serde_json::json;

#[test]
fn inline_pool_collisions_preserve_authored_text() {
    for (row, accepted) in [
        (json!({"text": "value", "texts": []}), true),
        (json!({"text": "", "texts": ["value"]}), true),
        (json!({"text": null, "texts": ["value"]}), true),
        (json!({"text": "value", "texts": null}), true),
        (json!({"text": "value", "texts": ["other"]}), false),
        (json!({"text": "", "texts": []}), false),
    ] {
        for named in [false, true] {
            for yaml in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let artifact_dir = directory.path().join("artifacts");
                let records = if named {
                    json!({"pool": [row.clone()]})
                } else {
                    json!([row.clone()])
                };
                let config = json!({"schemaVersion": "2.0", "benchmark": {
                    "model": "m", "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
                    "dataset": {"type": "file", "format": "random_pool", "records": records, "entries": 1},
                    "phases": {"type": "concurrency", "requests": 1, "concurrency": 1},
                    "artifacts": {"dir": artifact_dir},
                }});
                let (name, source) = if yaml {
                    ("config.yaml", serde_yaml::to_string(&config).unwrap())
                } else {
                    ("config.json", config.to_string())
                };
                let config_path = directory.path().join(name);
                std::fs::write(&config_path, source).unwrap();
                let output = Command::new(crate::dry_run_common::binary())
                    .args(["profile", "--config"])
                    .arg(config_path)
                    .args([
                        "--dry-run",
                        "--random-seed",
                        "42",
                        "--workers-max",
                        "1",
                        "--tokenizer",
                        "builtin",
                        "--export-level",
                        "raw",
                        "--ui",
                        "none",
                    ])
                    .output()
                    .unwrap();
                assert_eq!(
                    output.status.success(),
                    accepted,
                    "row={row} named={named} yaml={yaml}\nstdout={}\nstderr={}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                if accepted {
                    let rows = crate::dry_run_common::Artifacts { dir: artifact_dir }.raw_jsonl();
                    assert_eq!(rows.len(), 1);
                    assert_eq!(rows[0]["payload"]["messages"][0]["content"], "value");
                } else {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    assert!(
                        stdout.contains("mutually exclusive")
                            || stdout.contains("at least one modality")
                    );
                }
            }
        }
    }
}
