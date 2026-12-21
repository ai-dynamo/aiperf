// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual native raw-wire pool ordering and empty-modality regression vectors.

use std::process::Command;

use serde_json::{Value, json};

fn fixture() -> Value {
    let mut fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/dataset/v1/pool_review_goldens.json"
    ))
    .unwrap();
    let controls: Value = serde_json::from_str(include_str!(
        "../../../../contracts/dataset/v1/pool_native_controls.json"
    ))
    .unwrap();
    fixture["native_controls"] = controls["cases"].clone();
    fixture
}

fn capture(case: &Value, backend: &str, dataset_seed: Option<u64>, yaml: bool) -> Value {
    capture_source(case, backend, dataset_seed, yaml, false)
}

fn capture_source(
    case: &Value,
    backend: &str,
    dataset_seed: Option<u64>,
    yaml: bool,
    path_backed: bool,
) -> Value {
    let directory = tempfile::tempdir().unwrap();
    let artifact_dir = directory.path().join("artifacts");
    let mut dataset =
        json!({"type":"file", "format":"random_pool", "records":case["records"], "entries":8});
    if path_backed {
        let source = directory.path().join("source");
        match &case["records"] {
            Value::Array(rows) => {
                std::fs::write(
                    &source,
                    rows.iter()
                        .map(Value::to_string)
                        .collect::<Vec<_>>()
                        .join("\n"),
                )
                .unwrap();
            }
            Value::Object(pools) => {
                std::fs::create_dir(&source).unwrap();
                for (name, rows) in pools {
                    std::fs::write(
                        source.join(name),
                        rows.as_array()
                            .unwrap()
                            .iter()
                            .map(Value::to_string)
                            .collect::<Vec<_>>()
                            .join("\n"),
                    )
                    .unwrap();
                }
            }
            _ => panic!("array or named-pool records"),
        }
        dataset.as_object_mut().unwrap().remove("records");
        dataset["path"] = json!(source);
    }
    if let Some(batch) = case["options"].get("image_batch_size") {
        dataset["images"] = json!({"batch_size":batch});
    }
    if let Some(seed) = dataset_seed {
        dataset["random_seed"] = json!(seed);
    }
    let config = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"m", "endpoint":{"type":"chat", "url":"http://127.0.0.1:1"},
        "dataset":dataset, "phases":{"type":"concurrency", "requests":8, "concurrency":1},
        "artifacts":{"dir":artifact_dir},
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
        .arg(&config_path)
        .args(["--dry-run", "--random-seed"])
        .arg(case["run_seed"].as_u64().unwrap().to_string())
        .args([
            "--dataset-sampling-strategy",
            "sequential",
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
    assert!(
        output.status.success(),
        "{} backend={backend} dataset_seed={dataset_seed:?}\nstdout={}\nstderr={}",
        case["name"],
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let mut records = crate::dry_run_common::Artifacts { dir: artifact_dir }.raw_jsonl();
    records.sort_by_key(|row| row["metadata"]["global_dispatch_index"].as_u64().unwrap());
    assert_eq!(records.len(), 8);
    json!(
        records
            .iter()
            .map(|row| row["payload"]["messages"][0]["content"].clone())
            .collect::<Vec<_>>()
    )
}

fn control<'a>(fixture: &'a Value, name: &str, seed: u64, backend: &str) -> &'a Value {
    &fixture["native_controls"]
        .as_array()
        .unwrap()
        .iter()
        .find(|reference| {
            reference["name"] == name
                && reference["run_seed"] == seed
                && reference["backend"] == backend
        })
        .unwrap()["contents"]
}

#[test]
fn authored_pool_order_and_retained_dataset_root_reach_raw_wire() {
    let fixture = fixture();
    for case in fixture["review_cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["name"] == "authored_pool_order")
    {
        for backend in ["python", "rust"] {
            for dataset_seed in [None, Some(0), Some(99)] {
                let seed = dataset_seed.unwrap_or_else(|| case["run_seed"].as_u64().unwrap());
                let expected = if backend == "python" {
                    let reference = fixture["review_cases"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|reference| {
                            reference["name"] == case["name"] && reference["run_seed"] == seed
                        })
                        .unwrap();
                    json!(
                        reference["turns"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|turn| {
                                turn["texts"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .flat_map(|group| {
                                        group["contents"]
                                            .as_array()
                                            .unwrap()
                                            .iter()
                                            .map(|text| json!({"type":"text", "text":text}))
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .collect::<Vec<_>>()
                    )
                } else {
                    control(&fixture, "authored_pool_order", seed, backend).clone()
                };
                for yaml in [false, true] {
                    assert_eq!(
                        capture(case, backend, dataset_seed, yaml),
                        expected,
                        "run_seed={} dataset_seed={dataset_seed:?} backend={backend} yaml={yaml}",
                        case["run_seed"]
                    );
                }
            }
        }
    }
}

#[test]
fn modality_named_inline_pools_reach_raw_wire() {
    for name in ["text", "image"] {
        for with_neighbor in [false, true] {
            let mut records = json!({name: [{"text": "t1"}]});
            if with_neighbor {
                records["b_pool"] = json!([{"text": "b1"}]);
            }
            let case = json!({
                "name": name,
                "records": records,
                "options": {},
                "run_seed": 42,
            });
            for backend in ["python", "rust"] {
                for yaml in [false, true] {
                    let observed = capture(&case, backend, None, yaml);
                    for content in observed.as_array().unwrap() {
                        let mut texts = if with_neighbor {
                            content
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|part| part["text"].as_str().unwrap())
                                .collect::<Vec<_>>()
                        } else {
                            vec![content.as_str().unwrap()]
                        };
                        texts.sort_unstable();
                        assert_eq!(
                            texts,
                            if with_neighbor {
                                vec!["b1", "t1"]
                            } else {
                                vec!["t1"]
                            }
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn authored_inline_topology_matches_path_twins_on_both_rng_backends() {
    use base64::{Engine as _, engine::general_purpose::STANDARD};

    // Valid mono 16-bit PCM WAV: four silent 16 kHz samples, matching the
    // existing native Riva fixture. Chat audio takes format,b64, not a URL.
    let wav = STANDARD.encode(
        b"RIFF,\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80>\0\0\0}\0\0\x02\0\x10\0data\x08\0\0\0\0\0\0\0\0\0\0\0",
    );
    let audio = format!("wav,{wav}");
    for (field, content) in [
        ("texts", "hello"),
        ("images", "https://example.invalid/image.png"),
        ("audios", audio.as_str()),
        ("videos", "https://example.invalid/video.mp4"),
    ] {
        for count in [1, 2] {
            let case = json!({"name":format!("{field}-{count}"), "records":vec![json!({field:[content]});count], "options":{}, "run_seed":42});
            for backend in ["python", "rust"] {
                let expected = capture_source(&case, backend, None, false, true);
                // Require the authored modality to reach the raw request,
                // not merely the same vacuous payload in both source arms.
                let expected_content = match field {
                    "texts" => json!(content),
                    "images" => json!([{"type":"image_url", "image_url":{"url":content}}]),
                    "audios" => {
                        json!([{"type":"input_audio", "input_audio":{"format":"wav", "data":wav}}])
                    }
                    "videos" => json!([{"type":"video_url", "video_url":{"url":content}}]),
                    _ => unreachable!("the authored modality matrix is exhaustive"),
                };
                for observed in expected.as_array().unwrap() {
                    assert_eq!(
                        observed, &expected_content,
                        "{field} count={count} backend={backend}"
                    );
                }
                for yaml in [false, true] {
                    assert_eq!(
                        capture_source(&case, backend, None, yaml, false),
                        expected,
                        "{field} count={count} backend={backend} yaml={yaml}"
                    );
                }
            }
        }
    }
    for name in ["queries", "texts", "images"] {
        // Directory files sort by name; author the same order explicitly so
        // the twin comparison preserves, rather than hides, pool RNG order.
        let case = json!({"name":name, "records":{"a_pool":[{"text":"neighbor"}], name:[{"text":"first"},{"text":"second"}]}, "options":{}, "run_seed":42});
        for backend in ["python", "rust"] {
            let expected = capture_source(&case, backend, None, false, true);
            for yaml in [false, true] {
                assert_eq!(
                    capture_source(&case, backend, None, yaml, false),
                    expected,
                    "named {name} backend={backend} yaml={yaml}"
                );
            }
        }
    }
}

#[test]
fn empty_present_pool_matches_the_image_only_control_on_both_backends() {
    let fixture = fixture();
    for case in fixture["review_cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| case["name"] != "authored_pool_order")
    {
        for backend in ["python", "rust"] {
            let seed = case["run_seed"].as_u64().unwrap();
            let observed = capture(case, backend, None, false);
            assert_eq!(
                capture(case, backend, None, true),
                observed,
                "JSON/YAML image wire parity seed={seed} backend={backend}"
            );
            assert_eq!(
                &observed,
                control(&fixture, "image_only_control", seed, backend),
                "{} seed={seed} backend={backend}",
                case["name"]
            );
            if backend == "python" {
                let expected = json!(
                    case["turns"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|turn| {
                            turn["images"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .flat_map(|group| {
                                    group["contents"].as_array().unwrap().iter().map(
                                        |url| json!({"type":"image_url", "image_url":{"url":url}}),
                                    )
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                );
                assert_eq!(observed, expected, "actual oracle seed={seed}");
            }
        }
    }
}
