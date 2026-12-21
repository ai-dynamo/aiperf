// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Preparation: refusals, offline acquisition, and the resolved run.

use std::path::Path;

use serde_json::json;

use crate::hosted::{
    AuthoredRun, ConfigSource, EmbedError, HostEnvironment, ReplayEngine, RunOverrides, prepare,
};

/// A minimal scheduled document. `extra` is appended inside `benchmark:`.
fn document(extra: &str) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint: {{type: chat, url: http://127.0.0.1:8000}}\n\
\x20 tokenizer: {{name: builtin}}\n\
\x20 dataset: {{type: synthetic, entries: 4, prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{type: concurrency, concurrency: 1, requests: 2}}\n\
{extra}"
    )
}

fn prepare_text(text: &str) -> Result<crate::hosted::PreparedWorkload, EmbedError> {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(text),
            overrides: RunOverrides::default(),
        },
        &HostEnvironment::default(),
    )
}

fn prepare_with(
    text: &str,
    overrides: RunOverrides,
    env: &HostEnvironment,
) -> Result<crate::hosted::PreparedWorkload, EmbedError> {
    prepare(
        AuthoredRun {
            config: ConfigSource::Text(text),
            overrides,
        },
        env,
    )
}

#[cfg(unix)]
fn trusted_tempdir() -> tempfile::TempDir {
    let root = std::env::var_os("AIPERF_TEST_TEMP_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/tmp"));
    let root = std::fs::canonicalize(root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

/// The `Display` text of the error and every source in its chain.
fn error_chain(error: &EmbedError) -> String {
    let mut text = error.to_string();
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

fn refusal(text: &str, expected_what: &str, names_field: &str) {
    let error = match prepare_text(text) {
        Ok(_) => panic!("expected {expected_what:?} to be refused"),
        Err(error) => error,
    };
    match &error {
        EmbedError::Unsupported { what, why } => {
            assert_eq!(what, expected_what, "{error}");
            assert!(
                format!("{what} {why}").contains(names_field),
                "{expected_what:?} must name {names_field:?}: {what} / {why}"
            );
        }
        other => panic!("expected Unsupported for {expected_what:?}, got {other:?}"),
    }
}

#[test]
fn refuses_authored_transport_deadlines_without_silent_downgrade() {
    for (authored, expected) in [
        ("timeout: 0.01", "benchmark.endpoint.timeout"),
        (
            "readIdleTimeout: 0.01",
            "benchmark.endpoint.readIdleTimeout",
        ),
        (
            "read_idle_timeout: 0.01",
            "benchmark.endpoint.readIdleTimeout",
        ),
    ] {
        let text = document("").replace(
            "endpoint: {type: chat, url: http://127.0.0.1:8000}",
            &format!("endpoint: {{type: chat, url: http://127.0.0.1:8000, {authored}}}"),
        );
        refusal(&text, expected, expected);
    }
}

#[test]
fn disabled_and_unauthored_transport_deadlines_preserve_healthy_hosted_runs() {
    assert!(prepare_text(&document("")).is_ok());
    let text = document("").replace(
        "endpoint: {type: chat, url: http://127.0.0.1:8000}",
        "endpoint: {type: chat, url: http://127.0.0.1:8000, timeout: 0, readIdleTimeout: 0}",
    );
    assert!(prepare_text(&text).is_ok());
}

#[test]
fn refuses_agent_naming_the_authored_field() {
    refusal(
        &document(
            "  agent:\n    kind: native\n    preset: echo\n    limits: {model_calls: 4}\n    sampling: {temperature: 0.7, max_output_tokens: 8}\n",
        ),
        "workload agent",
        "benchmark.agent",
    );
}

#[test]
fn refuses_static_accuracy_naming_the_authored_field() {
    refusal(
        &document("  accuracy:\n    benchmark: mmlu\n"),
        "workload static_accuracy",
        "benchmark.accuracy",
    );
}

#[test]
fn refuses_shadow_replay_naming_the_authored_field() {
    // `dataset_streams` is its own dataset owner: it cannot be combined with
    // the singular `dataset` shorthand, so this document declares only it.
    let text = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint: {type: chat, url: http://127.0.0.1:8000}\n\
\x20 tokenizer: {name: builtin}\n\
\x20 dataset_streams:\n\
\x20   items: []\n\
\x20   reliability:\n\
\x20     partition_retry_limit: 3\n\
\x20     endpoint_retry_limit: 0\n\
\x20     export_retry_limit: 0\n\
\x20     retry_backoff_ms: 0\n\
\x20     partition_holes_before_admission_fence: null\n\
\x20     quarantines_before_admission_fence: null\n\
\x20     endpoint_failures_before_admission_fence: null\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 2}\n";
    refusal(text, "workload shadow_replay", "benchmark.dataset_streams");
}

#[test]
fn refuses_recorded_latency_naming_the_authored_field() {
    refusal(
        &document("  transport: {type: dry_run, latency_model: recorded}\n"),
        "benchmark.transport.latency_model recorded",
        "recorded latency",
    );
}

#[test]
fn refuses_multi_worker_runs_naming_the_authored_field() {
    refusal(
        &document("  runtime: {workers: 2}\n"),
        "benchmark.runtime.workers",
        "multi-worker",
    );
}

#[test]
fn refuses_the_shadow_replay_section_under_its_own_field() {
    refusal(
        &document(
            "  shadow_replay:\n    stream: s\n    actions: {}\n    time: {mode: relative}\n    ordering: {watermark: source_order, late: fail}\n    overload: {mode: backpressure}\n",
        ),
        "workload shadow_replay",
        "benchmark.shadow_replay",
    );
}

#[test]
fn refuses_distributed_runs_naming_the_authored_field() {
    refusal(
        &document("  runtime: {worker_groups: 2}\n"),
        "benchmark.runtime.worker_groups",
        "distributed",
    );
}

#[test]
fn refuses_audio_datasets_naming_the_format() {
    let text = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint: {type: chat, url: http://127.0.0.1:8000}\n\
\x20 tokenizer: {name: builtin}\n\
\x20 dataset: {type: file, format: hf_asr, path: /nonexistent/audio.jsonl, sampling: sequential, options: {}}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 2}\n";
    refusal(text, "dataset format hf_asr", "hf_asr");
}

#[test]
fn offline_tokenizer_cache_miss_fails_closed_naming_the_tokenizer() {
    let cache = tempfile::tempdir().expect("cache directory");
    let env = HostEnvironment {
        cache_dir: Some(cache.path().to_path_buf()),
        ..HostEnvironment::default()
    };
    let text = document("").replace("tokenizer: {name: builtin}", "tokenizer: {name: org/model}");
    let error = prepare_with(&text, RunOverrides::default(), &env)
        .err()
        .expect("an uncached tokenizer must fail offline");
    assert!(matches!(error, EmbedError::Dataset(_)), "{error:?}");
    let chain = error_chain(&error);
    assert!(chain.contains("org/model"), "{chain}");
    assert!(chain.contains("offline mode"), "{chain}");
}

fn seed_wordlevel_tokenizer(cache: &Path) {
    let commit = "0123456789abcdef0123456789abcdef01234567";
    let repository = cache.join("models--org--model");
    let snapshot = repository.join("snapshots").join(commit);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(repository.join("refs")).unwrap();
    std::fs::write(repository.join("refs/main"), commit).unwrap();
    std::fs::write(snapshot.join("tokenizer.json"), serde_json::json!({
        "version":"1.0", "truncation":null, "padding":null, "added_tokens":[], "normalizer":null,
        "pre_tokenizer":{"type":"Whitespace"}, "post_processor":null, "decoder":null,
        "model":{"type":"WordLevel","vocab":{"[UNK]":0,"hello":1,"world":2},"unk_token":"[UNK]"}
    }).to_string()).unwrap();
}

fn tokenizer_text_document() -> String {
    document("").replace("dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}", "dataset: {type: file, format: single_turn, sampling: sequential, records: [{text: hello world, output_length: 1}]}")
}

fn first_prompt_ids(workload: crate::hosted::PreparedWorkload) -> Vec<u32> {
    let mut host = workload
        .participant(crate::hosted::HostDisclosure {
            label: "tokenizer selection proof".into(),
            facts: Default::default(),
        })
        .unwrap();
    let output = host
        .start(
            crate::hosted::SimInstant::from_nanos(0),
            aiperf_results::metrics::native_report_observer_factory(),
            aiperf_results::server_metrics::native_server_metrics_accumulator_factory(),
        )
        .unwrap();
    output.submits[0].prompt.ids.to_vec()
}

#[test]
fn offline_tokenizer_cache_hit_succeeds() {
    let cache = tempfile::tempdir().expect("cache directory");
    seed_wordlevel_tokenizer(cache.path());
    let env = HostEnvironment {
        cache_dir: Some(cache.path().to_path_buf()),
        ..HostEnvironment::default()
    };
    let text = tokenizer_text_document()
        .replace("tokenizer: {name: builtin}", "tokenizer: {name: org/model}");
    let prepared = prepare_with(&text, RunOverrides::default(), &env)
        .expect("a cached tokenizer prepares offline");
    assert_eq!(prepared.summary().tokenizer, "org/model");
    assert_eq!(first_prompt_ids(prepared), vec![1, 2]);
}

#[test]
fn offline_tokenizer_pinned_to_an_uncached_revision_names_the_revision() {
    let cache = tempfile::tempdir().expect("cache directory");
    // The repository is cached at `main`; the run pins another commit.
    std::fs::create_dir_all(cache.path().join("models--org--model/snapshots/main"))
        .expect("cache the default revision");
    let env = HostEnvironment {
        cache_dir: Some(cache.path().to_path_buf()),
        ..HostEnvironment::default()
    };
    let text = document("").replace(
        "tokenizer: {name: builtin}",
        "tokenizer: {name: org/model, revision: abc123def456}",
    );
    let error = prepare_with(&text, RunOverrides::default(), &env)
        .err()
        .expect("an uncached pinned revision must fail offline");
    let chain = error_chain(&error);
    assert!(chain.contains("org/model"), "{chain}");
    assert!(
        chain.contains("abc123def456"),
        "the missing revision must be named: {chain}"
    );
}

#[test]
fn offline_public_source_without_a_type_fails_closed() {
    // The authoring decoder requires a source `type`, but a resolved run can
    // carry one without it (a programmatic producer, a catalog entry). The
    // acquisition check must fail closed rather than pass it through.
    let public: aiperf_core::config::model::dataset::PublicDataset =
        serde_json::from_value(json!({
            "name": "sharegpt",
            "format": "sharegpt",
            "source": {},
            "options": {},
            "sampling": "sequential"
        }))
        .expect("decode a public dataset with a typeless source");
    let error =
        crate::hosted::preparation::check_public_dataset(&public, &HostEnvironment::default())
            .expect_err("an untyped public source cannot be proven cached");
    let chain = error_chain(&error);
    assert!(
        chain.contains("acquisition source type"),
        "a missing source type must be named, not passed through: {chain}"
    );
}

#[test]
fn offline_hf_repository_directory_is_not_an_artifact_cache_hit() {
    let cache = tempfile::tempdir().expect("cache directory");
    // A directory and even an unrelated snapshot prove neither the revision
    // nor the requested subset/split's shards.
    std::fs::create_dir_all(cache.path().join("datasets--org--corpus/snapshots/other"))
        .expect("seed an unrelated snapshot");
    let env = HostEnvironment {
        cache_dir: Some(cache.path().to_path_buf()),
        ..HostEnvironment::default()
    };
    for revision in [None, Some("0123456789abcdef0123456789abcdef01234567")] {
        let mut source = json!({
            "type": "hugging_face", "dataset": "org/corpus",
            "subset": "default", "split": "train"
        });
        if let Some(revision) = revision {
            source["revision"] = json!(revision);
        }
        let public = serde_json::from_value(json!({
            "name": "sharegpt", "format": "sharegpt", "source": source,
            "options": {}, "sampling": "sequential"
        }))
        .expect("public dataset");
        let error = crate::hosted::preparation::check_public_dataset(&public, &env)
            .expect_err("a repository directory is not a cached artifact identity");
        assert!(matches!(&error, EmbedError::Dataset(_)), "{error:?}");
        let chain = error_chain(&error);
        assert!(chain.contains("org/corpus"), "{chain}");
        assert!(chain.contains(revision.unwrap_or("unpinned")), "{chain}");
    }
}

#[test]
fn offline_remote_dataset_cache_miss_names_the_reference() {
    let text = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint: {type: chat, url: http://127.0.0.1:8000}\n\
\x20 tokenizer: {name: builtin}\n\
\x20 dataset: {type: file, format: single_turn, path: https://offline.invalid/data.jsonl, sampling: sequential, options: {}}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 2}\n";
    let cache = tempfile::tempdir().expect("empty remote cache");
    let env = HostEnvironment {
        cache_dir: Some(cache.path().to_path_buf()),
        ..HostEnvironment::default()
    };
    let error = prepare_with(text, RunOverrides::default(), &env)
        .err()
        .expect("an uncached remote dataset must fail offline");
    assert!(matches!(&error, EmbedError::Dataset(_)), "{error:?}");
    let chain = error_chain(&error);
    // Only the enabled resolver reaches cache lookup; a build without the
    // feature must still refuse the acquisition, not attempt a fetch.
    #[cfg(feature = "remote-datasets")]
    {
        assert!(chain.contains("offline.invalid"), "{chain}");
        assert!(chain.contains("offline mode"), "{chain}");
    }
    #[cfg(not(feature = "remote-datasets"))]
    assert!(
        chain.contains("remote dataset references require the `remote-datasets` feature"),
        "{chain}"
    );
}

#[cfg(all(unix, feature = "remote-datasets"))]
#[test]
fn offline_dag_precheck_requires_authored_stop() {
    use std::io::{Read as _, Write as _};
    const DAG: &[u8] = include_bytes!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/dag/small.dag.jsonl"
    ));
    let cache = trusted_tempdir();
    let selected = cache.path().join("embed-offline-cache");
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let origin = std::thread::spawn(move || {
        for _ in 0..3 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut request = [0_u8; 2048];
            let read = stream.read(&mut request).unwrap();
            let request = String::from_utf8_lossy(&request[..read]);
            let body = if request.contains(".aiperf.json") {
                "{\"aiperf_manifest_version\":1,\"format\":\"dag_jsonl\"}".as_bytes()
            } else {
                DAG
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n",
                body.len()
            );
            stream.write_all(response.as_bytes()).unwrap();
            if !request.starts_with("HEAD ") {
                stream.write_all(body).unwrap();
            }
        }
    });
    let reference = format!("http://{address}/small.dag.jsonl");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        aiperf_workloads::dataset::remote::resolve_input_file_with_constraints(
            &reference,
            Some("dag_jsonl"),
            aiperf_workloads::dataset::remote::ResolveConstraints {
                authored_profiling_stop: true,
                cache_root: Some(selected.as_path()),
                ..Default::default()
            },
        )
        .await
        .expect("seed the verified DAG cache")
    });
    origin
        .join()
        .expect("origin served HEAD, sidecar, and data");
    let env = HostEnvironment {
        cache_dir: Some(selected),
        ..HostEnvironment::default()
    };
    let config = |authored_stop: bool| aiperf_core::config::model::BenchmarkConfig {
        datasets: Some(vec![
            serde_json::from_value(serde_json::json!({
                "type": "file",
                "format": "dag_jsonl",
                "sampling": "sequential",
                "path": reference,
                "options": {},
            }))
            .unwrap(),
        ]),
        phases: Some(vec![
            serde_json::from_value(serde_json::json!({
                "name": "profiling",
                "kind": "profiling",
                "type": "concurrency",
                "requests": 10,
                "concurrency": 1,
                "exclude_from_results": false,
                "seamless": false,
            }))
            .unwrap(),
        ]),
        input_config_fields: authored_stop.then(|| {
            std::collections::BTreeSet::from([
                aiperf_workloads::input::dataset_input::AUTHORED_PROFILING_STOP_FIELD.to_owned(),
            ])
        }),
        ..Default::default()
    };
    let error = aiperf_workloads::hosted::preparation::check_datasets(&config(false), &env)
        .expect_err("the implicit request floor is not an embed stop condition");
    let chain = error_chain(&error);
    assert!(chain.contains("explicit stop condition"), "{chain}");
    aiperf_workloads::hosted::preparation::check_datasets(&config(true), &env)
        .expect("an explicitly authored embed stop accepts verified offline bytes");
}

#[cfg(all(unix, feature = "remote-datasets"))]
#[test]
fn offline_remote_file_uses_the_host_selected_production_cache_for_precheck_and_load() {
    const ROOT: &str = "AIPERF_EMBED_OFFLINE_REMOTE_FILE_TEST_ROOT";
    if let Ok(root) = std::env::var(ROOT) {
        use std::io::{Read as _, Write as _};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let root = Path::new(&root);
        let selected = root.join("selected-remote-cache");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let requests = std::sync::Arc::new(AtomicUsize::new(0));
        let counted = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                counted.fetch_add(1, Ordering::SeqCst);
                let mut request = [0_u8; 4096];
                let read = stream.read(&mut request).unwrap_or(0);
                let request = String::from_utf8_lossy(&request[..read]);
                let body = b"{\"text\":\"hello world prompt\",\"output_length\":1}\n";
                let response = if request.contains(".aiperf.json") {
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_owned()
                } else {
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        String::from_utf8_lossy(body)
                    )
                };
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        let reference = format!("http://{address}/data.jsonl");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            aiperf_workloads::dataset::remote::resolve_input_file_with_constraints(
                &reference,
                Some("single_turn"),
                aiperf_workloads::dataset::remote::ResolveConstraints {
                    cache_root: Some(selected.as_path()),
                    ..Default::default()
                },
            )
            .await
            .unwrap()
        });
        let origin_requests = requests.load(Ordering::SeqCst);
        let text = document("").replace(
            "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
            &format!(
                "dataset: {{type: file, format: single_turn, path: {reference}, sampling: sequential, options: {{}}}}"
            ),
        );
        let env = HostEnvironment {
            cache_dir: Some(selected),
            ..HostEnvironment::default()
        };
        let prepared = prepare_with(&text, RunOverrides::default(), &env)
            .unwrap_or_else(|error| panic!("offline remote file: {}", error_chain(&error)));
        assert!(!first_prompt_ids(prepared).is_empty());
        assert_eq!(requests.load(Ordering::SeqCst), origin_requests);
        return;
    }

    let root = trusted_tempdir();
    let ambient = root.path().join("empty-ambient-cache");
    std::fs::create_dir_all(&ambient).unwrap();
    let root_text = root.path().to_str().unwrap().to_owned();
    let ambient_text = ambient.to_str().unwrap().to_owned();
    let completed = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::offline_remote_file_uses_the_host_selected_production_cache_for_precheck_and_load"
        ),
        &[
            (ROOT, Some(&root_text)),
            ("AIPERF_DATASET_REMOTE_CACHE_DIR", Some(&ambient_text)),
            ("HF_HOME", Some(&ambient_text)),
        ],
    );
    assert!(completed.is_some(), "the parent runs the isolated child");
}

#[cfg(all(unix, feature = "remote-datasets"))]
#[test]
fn online_remote_file_uses_the_host_selected_production_cache_for_load() {
    const ROOT: &str = "AIPERF_EMBED_ONLINE_REMOTE_FILE_TEST_ROOT";
    if let Ok(root) = std::env::var(ROOT) {
        use std::io::{Read as _, Write as _};

        let root = Path::new(&root);
        let selected = root.join("selected-remote-cache");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let captured = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut request = [0_u8; 4096];
                let read = stream.read(&mut request).unwrap_or(0);
                let request = String::from_utf8_lossy(&request[..read]).into_owned();
                captured.lock().unwrap().push(request.clone());
                let body = b"{\"text\":\"hello world prompt\",\"output_length\":1}\n";
                let response = if request.contains(".aiperf.json") {
                    "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        .to_owned()
                } else {
                    let payload = if request.starts_with("HEAD ") {
                        String::new()
                    } else {
                        String::from_utf8_lossy(body).into_owned()
                    };
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"v1\"\r\nConnection: close\r\n\r\n{payload}",
                        body.len(),
                    )
                };
                stream.write_all(response.as_bytes()).unwrap();
            }
        });
        let reference = format!("http://{address}/data.jsonl");
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            aiperf_workloads::dataset::remote::resolve_input_file_with_constraints(
                &reference,
                Some("single_turn"),
                aiperf_workloads::dataset::remote::ResolveConstraints {
                    cache_root: Some(selected.as_path()),
                    ..Default::default()
                },
            )
            .await
            .unwrap()
        });
        let origin_requests = requests.lock().unwrap().len();
        let text = document("").replace(
            "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
            &format!(
                "dataset: {{type: file, format: single_turn, path: {reference}, sampling: sequential, options: {{}}}}"
            ),
        );
        let env = HostEnvironment {
            cache_dir: Some(selected),
            offline: false,
            ..HostEnvironment::default()
        };
        let prepared = prepare_with(&text, RunOverrides::default(), &env)
            .unwrap_or_else(|error| panic!("online remote file: {}", error_chain(&error)));
        assert!(!first_prompt_ids(prepared).is_empty());
        let requests = requests.lock().unwrap();
        assert!(
            requests[origin_requests..]
                .iter()
                .any(|request| request.starts_with("HEAD /data.jsonl ")),
            "the online load must revalidate through the remote resolver"
        );
        assert!(
            requests[origin_requests..]
                .iter()
                .all(|request| !request.starts_with("GET /data.jsonl ")),
            "the host-selected warm cache must avoid the ambient root's full download"
        );
        return;
    }

    let root = trusted_tempdir();
    let ambient = root.path().join("empty-ambient-cache");
    std::fs::create_dir_all(&ambient).unwrap();
    let root_text = root.path().to_str().unwrap().to_owned();
    let ambient_text = ambient.to_str().unwrap().to_owned();
    let completed = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::online_remote_file_uses_the_host_selected_production_cache_for_load"
        ),
        &[
            (ROOT, Some(&root_text)),
            ("AIPERF_DATASET_REMOTE_CACHE_DIR", Some(&ambient_text)),
            ("HF_HOME", Some(&ambient_text)),
        ],
    );
    assert!(completed.is_some(), "the parent runs the isolated child");
}

#[cfg(all(unix, feature = "remote-datasets"))]
#[test]
fn offline_untyped_remote_graph_fails_without_origin_or_ambient_cache() {
    const ROOT: &str = "AIPERF_EMBED_OFFLINE_UNTYPED_GRAPH_TEST_ROOT";
    if let Ok(root) = std::env::var(ROOT) {
        let selected = Path::new(&root).join("empty-selected-cache");
        std::fs::create_dir_all(&selected).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let reference = format!("http://{}/small.dag.jsonl", listener.local_addr().unwrap());
        // An explicit replay engine makes the untyped remote input a graph.
        let text = document("  replay_engine: graph\n").replace(
            "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
            &format!(
                "dataset: {{type: file, path: {reference}, sampling: sequential, options: {{}}}}"
            ),
        );
        let env = HostEnvironment {
            cache_dir: Some(selected),
            ..HostEnvironment::default()
        };
        let error = prepare_with(&text, RunOverrides::default(), &env)
            .err()
            .expect("manifestless hosted input fails before acquisition");
        let chain = error_chain(&error);
        assert!(
            chain.contains("prepare and pin it before static admission"),
            "{chain}"
        );
        assert!(
            listener.accept().is_err(),
            "hosted preparation contacted the origin"
        );
        return;
    }
    let root = trusted_tempdir();
    let ambient = root.path().join("empty-ambient-cache");
    std::fs::create_dir_all(&ambient).unwrap();
    let root_text = root.path().to_str().unwrap().to_owned();
    let ambient_text = ambient.to_str().unwrap().to_owned();
    let completed = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::offline_untyped_remote_graph_fails_without_origin_or_ambient_cache"
        ),
        &[
            (ROOT, Some(&root_text)),
            ("AIPERF_DATASET_REMOTE_CACHE_DIR", Some(&ambient_text)),
            ("HF_HOME", Some(&ambient_text)),
        ],
    );
    assert!(completed.is_some(), "the parent runs the isolated child");
}

#[cfg(all(unix, feature = "remote-datasets"))]
#[test]
fn online_untyped_remote_graph_fails_before_netrc_or_origin() {
    const ROOT: &str = "AIPERF_EMBED_ONLINE_UNTYPED_GRAPH_TEST_ROOT";
    const CANARY: &str = "hosted-netrc-canary";
    if let Ok(root) = std::env::var(ROOT) {
        let selected = Path::new(&root).join("empty-selected-cache");
        std::fs::create_dir_all(&selected).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let reference = format!("http://{}/small.dag.jsonl", listener.local_addr().unwrap());
        // An explicit replay engine makes the untyped remote input a graph.
        let text = document("  replay_engine: graph\n").replace(
            "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
            &format!(
                "dataset: {{type: file, path: {reference}, sampling: sequential, options: {{}}}}"
            ),
        );
        let env = HostEnvironment {
            cache_dir: Some(selected),
            offline: false,
            ..HostEnvironment::default()
        };
        let error = prepare_with(&text, RunOverrides::default(), &env)
            .err()
            .expect("manifestless hosted input fails before credential use");
        let chain = error_chain(&error);
        assert!(
            chain.contains("prepare and pin it before static admission"),
            "{chain}"
        );
        assert!(
            listener.accept().is_err(),
            "hosted preparation used .netrc or contacted the origin"
        );
        return;
    }
    let root = trusted_tempdir();
    let ambient = root.path().join("empty-ambient-cache");
    let home = root.path().join("fake-home");
    std::fs::create_dir_all(&ambient).unwrap();
    std::fs::create_dir_all(&home).unwrap();
    let netrc = home.join(".netrc");
    std::fs::write(
        &netrc,
        format!("machine 127.0.0.1 login hosted password {CANARY}\n"),
    )
    .unwrap();
    let root_text = root.path().to_str().unwrap().to_owned();
    let ambient_text = ambient.to_str().unwrap().to_owned();
    let home_text = home.to_str().unwrap().to_owned();
    let netrc_text = netrc.to_str().unwrap().to_owned();
    let completed = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::online_untyped_remote_graph_fails_before_netrc_or_origin"
        ),
        &[
            (ROOT, Some(&root_text)),
            ("AIPERF_DATASET_REMOTE_CACHE_DIR", Some(&ambient_text)),
            ("HF_HOME", Some(&ambient_text)),
            ("HOME", Some(&home_text)),
            ("NETRC", Some(&netrc_text)),
        ],
    );
    assert!(completed.is_some(), "the parent runs the isolated child");
}

/// Offline preparation of a fully cached, pinned Hugging Face dataset reaches
/// no network at all — not only in the precheck, but in the load itself.
///
/// The cache sits at the host's explicit `cache_dir`, never at the ambient
/// `HF_HOME`, and each shard is an extensionless content-addressed blob behind
/// a snapshot link, as the hub lays it out. Every route the child could reach
/// the network by is pointed at a recording listener this parent holds: the
/// dataset download lane's proxy (`HTTPS_PROXY`, which observes the revision
/// metadata request to its hard-coded host) and `HF_ENDPOINT` (the `hf-hub`
/// shard download). A pinned commit and a branch ref are both exercised: the
/// branch has no metadata cache key on the online route, so it would issue the
/// metadata request; the commit would download its shard through `hf-hub`
/// from the empty ambient cache.
#[cfg(unix)]
#[test]
fn offline_cached_hugging_face_dataset_prepares_with_no_network_attempt() {
    use std::io::Read as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const ROOT: &str = "AIPERF_EMBED_OFFLINE_HF_TEST_ROOT";
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    if let Ok(root) = std::env::var(ROOT) {
        // Child: build the verified cache, then prepare offline end to end.
        let root = Path::new(&root);
        let hub = root.join("hub");
        let repository = hub.join("datasets--org--corpus");
        let blob = repository.join("blobs").join("a1b2c3d4e5f6");
        // The `hf` composer admits prompts of at least four tokens.
        let body = b"{\"text\": \"the cached hello world prompt\"}\n\
                     {\"text\": \"a second cached world hello prompt\"}\n";
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, body).unwrap();
        let shard = repository
            .join("snapshots")
            .join(COMMIT)
            .join("data/train.jsonl");
        std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &shard).unwrap();
        std::fs::create_dir_all(repository.join("refs")).unwrap();
        std::fs::write(repository.join("refs/main"), COMMIT).unwrap();
        // The acquisition policy captures ambient `HF_ENDPOINT` as the Hub
        // authority and keys revision metadata on it; seed under that same
        // authority (the parent's recording listener).
        let endpoint = std::env::var("HF_ENDPOINT").expect("the parent names the Hub authority");
        aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(root.join("aiperf"))
            .seed_cache_entry(
                &aiperf_workloads::dataset::huggingface::revision_cache_key(
                    &endpoint,
                    "org/corpus",
                    COMMIT,
                )
                .unwrap(),
                json!({"sha": COMMIT, "siblings": [
                    {"rfilename": "data/train.jsonl", "size": body.len()}
                ]})
                .to_string()
                .as_bytes(),
            )
            .unwrap();
        let env = HostEnvironment {
            cache_dir: Some(hub),
            ..HostEnvironment::default()
        };
        assert!(env.offline, "the default host environment is cache-only");
        for revision in [COMMIT, "main"] {
            let text = document("").replace(
                "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
                &format!(
                    "dataset: {{type: public, source: {{type: hugging_face, dataset: org/corpus, \
                     subset: default, split: train, revision: {revision}, layout: hf, \
                     textColumn: text, outputLen: 4}}}}"
                ),
            );
            let prepared = prepare_with(&text, RunOverrides::default(), &env)
                .unwrap_or_else(|error| panic!("revision {revision}: {}", error_chain(&error)));
            assert!(
                !first_prompt_ids(prepared).is_empty(),
                "revision {revision}: the cached rows reach the prepared prompts"
            );
        }
        return;
    }

    // Parent: hold the recording listener for the child's whole run.
    let root = trusted_tempdir();
    std::fs::create_dir_all(root.path().join("ambient-hf-home")).unwrap();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("recording listener");
    let address = format!("http://{}", listener.local_addr().unwrap());
    let attempts = std::sync::Arc::new(AtomicUsize::new(0));
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
    {
        let (attempts, seen) = (attempts.clone(), seen.clone());
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                attempts.fetch_add(1, Ordering::SeqCst);
                let mut head = [0_u8; 256];
                let read = stream.read(&mut head).unwrap_or(0);
                seen.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&head[..read]).into_owned());
                // Dropping the stream refuses the request.
            }
        });
    }
    let root_text = root.path().to_str().unwrap().to_owned();
    let aiperf_cache = root.path().join("aiperf").to_str().unwrap().to_owned();
    let ambient = root
        .path()
        .join("ambient-hf-home")
        .to_str()
        .unwrap()
        .to_owned();
    let completed = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::offline_cached_hugging_face_dataset_prepares_with_no_network_attempt"
        ),
        &[
            (ROOT, Some(&root_text)),
            ("AIPERF_DATASET_CACHE_DIR", Some(&aiperf_cache)),
            ("HF_HOME", Some(&ambient)),
            // Keep the operator's token out of the offline proof's environment.
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("HF_ENDPOINT", Some(&address)),
            ("HTTPS_PROXY", Some(&address)),
            ("https_proxy", Some(&address)),
            ("HTTP_PROXY", Some(&address)),
            ("http_proxy", Some(&address)),
            ("ALL_PROXY", Some(&address)),
            ("NO_PROXY", None),
            ("no_proxy", None),
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("AIPERF_DATASET_REMOTE_OFFLINE", None),
            ("AIPERF_DATASET_HF_ROUTE", None),
        ],
    );
    assert!(completed.is_some(), "the parent runs the isolated child");
    assert_eq!(
        attempts.load(Ordering::SeqCst),
        0,
        "offline preparation reached the network: {:?}",
        seen.lock().unwrap()
    );
}

/// The offline precheck and the actual public-dataset load use the host's
/// injected mirror even when the process has no ambient `HF_ENDPOINT`.
#[cfg(unix)]
#[test]
fn offline_cached_mirror_prepares_with_injected_endpoint_and_ambient_endpoint_unset() {
    const ROOT: &str = "AIPERF_EMBED_OFFLINE_HF_MIRROR_TEST_ROOT";
    const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
    const MIRROR: &str = "http://127.0.0.1:9";
    if let Ok(root) = std::env::var(ROOT) {
        let root = Path::new(&root);
        let hub = aiperf_workloads::dataset::huggingface::automatic_hf_hub_cache_path(MIRROR)
            .expect("the automatic mirror cache root resolves");
        let repository = hub.join("datasets--org--corpus");
        let blob = repository.join("blobs").join("a1b2c3d4e5f6");
        let body = b"{\"text\": \"the cached hello world prompt\"}\n\
                     {\"text\": \"a second cached world hello prompt\"}\n";
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, body).unwrap();
        let shard = repository
            .join("snapshots")
            .join(COMMIT)
            .join("data/train.jsonl");
        std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &shard).unwrap();
        std::fs::create_dir_all(repository.join("refs")).unwrap();
        std::fs::write(repository.join("refs/main"), COMMIT).unwrap();
        aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(root.join("aiperf"))
            .seed_cache_entry(
                &aiperf_workloads::dataset::huggingface::revision_cache_key(
                    MIRROR,
                    "org/corpus",
                    COMMIT,
                )
                .unwrap(),
                json!({"sha": COMMIT, "siblings": [
                    {"rfilename": "data/train.jsonl", "size": body.len()}
                ]})
                .to_string()
                .as_bytes(),
            )
            .unwrap();
        let env = HostEnvironment {
            hf_endpoint: MIRROR.to_owned(),
            ..Default::default()
        };
        assert!(env.offline);
        assert!(env.cache_dir.is_none());
        assert_eq!(
            std::env::var("HF_ENDPOINT"),
            Err(std::env::VarError::NotPresent)
        );
        let text = document("").replace(
            "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
            &format!(
                "dataset: {{type: public, source: {{type: hugging_face, dataset: org/corpus, \
                 subset: default, split: train, revision: {COMMIT}, layout: hf, \
                 textColumn: text, outputLen: 4}}}}"
            ),
        );
        let prepared = prepare_with(&text, RunOverrides::default(), &env)
            .unwrap_or_else(|error| panic!("full hosted preparation: {}", error_chain(&error)));
        assert!(
            !first_prompt_ids(prepared).is_empty(),
            "the mirror-cached rows reach the prepared prompts"
        );
        return;
    }

    let root = trusted_tempdir();
    let root_text = root.path().to_str().unwrap().to_owned();
    let aiperf_cache = root.path().join("aiperf").to_str().unwrap().to_owned();
    let hf_home = root.path().join("hf-home").to_str().unwrap().to_owned();
    let completed = aiperf_test_support::isolation::captured_child_output(
        concat!(
            module_path!(),
            "::offline_cached_mirror_prepares_with_injected_endpoint_and_ambient_endpoint_unset"
        ),
        &[
            (ROOT, Some(&root_text)),
            ("AIPERF_DATASET_CACHE_DIR", Some(&aiperf_cache)),
            ("HF_HOME", Some(&hf_home)),
            ("HF_HUB_CACHE", None),
            ("HUGGINGFACE_HUB_CACHE", None),
            ("XDG_CACHE_HOME", None),
            ("HF_ENDPOINT", None),
            ("HF_TOKEN", None),
            ("HUGGING_FACE_HUB_TOKEN", None),
            ("HF_TOKEN_PATH", None),
            ("HF_HUB_OFFLINE", None),
            ("TRANSFORMERS_OFFLINE", None),
            ("AIPERF_DATASET_REMOTE_OFFLINE", None),
            ("AIPERF_DATASET_HF_ROUTE", None),
        ],
    );
    assert!(completed.is_some(), "the parent runs the isolated child");
}

#[test]
fn resolved_document_matches_the_profile_resolution_golden() {
    let prepared = prepare_text(&document("")).expect("prepare the minimal document");
    let actual = serde_json::to_value(&prepared.resolved_run().run.cfg)
        .expect("serialize the resolved configuration");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/hosted/fixtures/synthetic_minimal_resolved_cfg.json");
    if std::env::var_os("AIPERF_CAPTURE_EMBED_RESOLUTION").is_some() {
        std::fs::create_dir_all(fixture.parent().expect("fixture directory"))
            .expect("create fixture directory");
        std::fs::write(
            &fixture,
            serde_json::to_string_pretty(&actual).expect("serialize fixture"),
        )
        .expect("write fixture");
    }
    let expected: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(&fixture).expect("read the profile resolution golden"),
    )
    .expect("parse the profile resolution golden");
    assert_eq!(actual, expected);
}

/// Preparation resolves the replay engine and writes it into the run. The
/// downstream consumer reads that field: changing the authored phase after
/// preparation does not re-derive a different engine.
#[test]
fn replay_engine_is_resolved_by_preparation_and_read_from_the_run() {
    let text = serde_json::json!({
        "schemaVersion":"2.0", "benchmark": {
            "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
            "tokenizer":{"name":"builtin"}, "replay_engine":"graph",
            "dataset":{"type":"file","format":"weka_trace","sampling":"sequential",
                "prompts":{"corpus":"sonnet"}, "synthesis":{"cache_bust_target":"none"},
                "records":[{"id":"root","models":["mock-model"],"block_size":8,"hash_id_scope":"local",
                    "requests":[{"t":0.0,"type":"n","model":"mock-model","in":16,"out":1,"hash_ids":[1,2],"api_time":0.001}]}]},
            "phases":{"name":"profiling","type":"concurrency","concurrency":1,"requests":1}
        }
    }).to_string();
    let prepared = prepare_text(&text).expect("WEKA GRAPH prepares through the graph body");
    assert_eq!(
        prepared.summary().family,
        crate::hosted::WorkloadFamily::Graph
    );
    assert_eq!(
        prepared.summary().replay_engine,
        Some((ReplayEngine::Graph, crate::hosted::EngineReason::Explicit))
    );
    let mut run = prepared.resolved_run().clone();
    // Exercise the implicit fixed-schedule selector independently of source
    // timing validation, then keep its recorded choice when phases change.
    run.run.cfg.replay_engine = None;
    run.run.cfg.phases = Some(vec![serde_json::from_value(serde_json::json!({"name":"profiling","type":"fixed_schedule","auto_offset":true,"exclude_from_results":false,"seamless":false})).unwrap()]);
    assert_eq!(
        crate::hosted::preparation::resolve_replay_engine(&mut run).unwrap(),
        Some((
            ReplayEngine::Graph,
            crate::hosted::EngineReason::FixedScheduleReroute
        ))
    );
    // The consumer reads the engine written at preparation, even when the
    // phase which caused the reroute is subsequently absent.
    let mut cfg = run.run.cfg;
    cfg.phases = None;
    assert!(!aiperf_core::config::model::workload_kind::has_profiling_fixed_schedule(&cfg));
    assert_eq!(
        aiperf_core::config::model::replay_engine::ReplayEngine::resolve_for_run(
            Some("weka_trace"),
            cfg.replay_engine.as_deref(),
            aiperf_core::config::model::workload_kind::has_profiling_fixed_schedule(&cfg),
            false,
        )
        .expect("resolve the prepared engine"),
        aiperf_core::config::model::replay_engine::ReplayEngine::Graph
    );
}

/// Field-level acceptance for `PreparationSummary`.
///
/// AISim's host reads these fields to decide what it is about to run and to label
/// the result. They are asserted here together, on one prepared workload, because
/// a summary can be individually plausible and jointly wrong: family drives
/// composition, the engine and its reason drive which runtime is used, the
/// identity mix and salted count drive what the report claims. The corpus-width
/// assertion only pins this fixture's absent override, not host configuration.
#[test]
fn preparation_summary_reports_the_load_bearing_fields_together() {
    let text = serde_json::json!({
        "schemaVersion":"2.0", "benchmark": {
            "model":"mock-model", "endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
            "tokenizer":{"name":"builtin"}, "replay_engine":"graph",
            "dataset":{"type":"file","format":"weka_trace","sampling":"sequential",
                "cache_bust":{"target":"system_prefix"},
                "prompts":{"corpus":"sonnet"},
                "records":[{"id":"root","models":["mock-model"],"block_size":8,"hash_id_scope":"local",
                    "requests":[{"t":0.0,"type":"n","model":"mock-model","in":16,"out":1,"hash_ids":[1,2],"api_time":0.001}]}]},
            "phases":{"name":"profiling","type":"concurrency","concurrency":1,"requests":1}
        }
    }).to_string();
    let prepared = prepare_text(&text).expect("WEKA GRAPH prepares through the graph body");
    let summary = prepared.summary();

    // Which composition runs.
    assert_eq!(summary.family, crate::hosted::WorkloadFamily::Graph);
    assert_eq!(
        summary.replay_engine,
        Some((ReplayEngine::Graph, crate::hosted::EngineReason::Explicit)),
        "an authored replay_engine must be reported as explicit, not inferred"
    );

    // What the report may claim about the load.
    assert_eq!(
        summary.requests,
        Some(1),
        "a closed-loop phase with a requests count reports that count"
    );
    assert_eq!(summary.sessions, 1, "one authored record is one session");
    assert_eq!(
        summary.prompt_identity.length_only_tokens, 0,
        "a WEKA row with hash ids carries authored identity, not a recorded length"
    );
    assert!(
        summary.prompt_identity.authored_tokens > 0,
        "authored identity must be reported, not silently zero"
    );
    assert_eq!(
        summary.cache_salted_requests, 1,
        "every prepared request carries the authored cache-bust salt"
    );
    // This fixture authors record `block_size: 8` but supplies no
    // `corpus_block_tokens` override. The summary reports the optional override,
    // not the record's geometry, so None only pins this fixture's absent-override
    // behavior. No host KV width is varied here; this proves no host isolation.
    assert!(
        summary.corpus_block_tokens.is_none(),
        "the fixture has no corpus-width override; record block_size 8 is not projected into this field"
    );
}

#[test]
fn unapplied_shard_override_is_not_silently_ignored() {
    let overrides = RunOverrides {
        shard: Some(crate::hosted::ShardSelection {
            index: 0,
            count: std::num::NonZeroUsize::new(2).expect("nonzero"),
            total: std::num::NonZeroUsize::new(4).expect("nonzero"),
        }),
        ..RunOverrides::default()
    };
    let error = prepare_with(&document(""), overrides, &HostEnvironment::default())
        .err()
        .expect("a shard selection is not yet lowered");
    assert!(
        matches!(error, EmbedError::NotImplemented { operation } if operation == "shard selection"),
        "{error:?}"
    );
}

/// The summary's media and cache-salt counts are derived from the authored
/// dataset, so an engine build can refuse what the document actually asks
/// for. A hardcoded empty list would make that refusal
/// unreachable.
#[test]
fn summary_reports_authored_media_and_salted_requests() {
    let text = "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint: {type: chat, url: http://127.0.0.1:8000}\n\
\x20 tokenizer: {name: builtin}\n\
\x20 dataset:\n\
\x20   type: synthetic\n\
\x20   entries: 4\n\
\x20   images: {batch_size: 1, format: png, height: {value: 8}, width: {value: 8}, source: noise, source_sampling: sequential}\n\
\x20   prompts: {isl: 8, osl: 4, cache_bust: {target: system_prefix}}\n\
\x20 phases: {type: concurrency, concurrency: 1, requests: 2}\n";
    // Summary projection, not end-to-end: there is no processor geometry
    // provider for images, and ordinary cache-bust marker assembly belongs to
    // Public preparation refuses both rather than accepting false labels.
    let summary = crate::hosted::preparation::authored_summary_for_test(text);
    assert_eq!(summary.media_kinds, vec![crate::hosted::MediaKind::Image]);
    assert_eq!(summary.cache_salted_requests, 2);
}

#[test]
fn grouped_run_resolves_the_consistent_seed() {
    let text = document("").replace(
        "schemaVersion: \"2.0\"\n",
        "schemaVersion: \"2.0\"\nmultiRun: {numRuns: 2}\n",
    );
    let prepared = prepare_text(&text).expect("prepare a grouped run without a seed");
    assert_eq!(prepared.resolved_run().run.random_seed, Some(42));
    assert_eq!(prepared.summary().provenance.seed, 42);
}

#[test]
fn summary_reports_authored_request_and_token_counts() {
    let prepared = prepare_text(&document("")).expect("prepare the minimal document");
    assert_eq!(prepared.summary().requests, Some(2));
    // Inventory counts all four prepared entries, not the two planned sends.
    assert_eq!(prepared.summary().prompt_tokens, 32);
    assert_eq!(prepared.summary().requested_output_tokens, 16);
}

#[test]
fn resolved_run_backstop_refuses_multi_worker_runs() {
    let prepared = prepare_text(&document("")).expect("prepare the minimal document");
    let mut request = prepared.resolved_run().clone();
    let runtime = request
        .run
        .cfg
        .runtime
        .as_mut()
        .expect("a resolved scheduled run carries a runtime block");
    runtime.workers = Some(2);
    let error = crate::hosted::preparation::refuse_resolved_run(&request)
        .expect_err("the resolved-run guard must refuse multi-worker runs");
    assert!(
        matches!(&error, EmbedError::Unsupported { what, .. } if what == "benchmark.runtime.workers"),
        "{error:?}"
    );
}

#[test]
fn summary_reports_no_media_or_salt_for_a_plain_document() {
    let prepared = prepare_text(&document("")).expect("prepare the plain document");
    assert!(prepared.summary().media_kinds.is_empty());
    assert_eq!(prepared.summary().cache_salted_requests, 0);
}

#[test]
fn offline_builtin_policy_selects_a_different_tokenizer() {
    let cache = tempfile::tempdir().expect("cache");
    seed_wordlevel_tokenizer(cache.path());
    let text = tokenizer_text_document()
        .replace("tokenizer: {name: builtin}", "tokenizer: {name: org/model}");
    let env = HostEnvironment {
        cache_dir: Some(cache.path().to_path_buf()),
        ..HostEnvironment::default()
    };
    let authored = prepare_with(&text, RunOverrides::default(), &env).expect("as authored");
    assert_eq!(authored.summary().tokenizer, "org/model");
    let env = {
        let mut value: HostEnvironment = env;
        value.tokenizer = crate::hosted::TokenizerPolicy::OfflineBuiltin {
            encoding: "cl100k_base".into(),
        };
        value
    };
    let builtin = prepare_with(&text, RunOverrides::default(), &env).expect("offline builtin");
    assert_eq!(
        builtin
            .resolved_run()
            .run
            .cfg
            .tokenizer
            .as_ref()
            .unwrap()
            .name
            .as_deref(),
        Some("cl100k_base")
    );
    assert!(builtin.summary().tokenizer.contains("OfflineBuiltin"));
    assert_ne!(authored.summary().tokenizer, builtin.summary().tokenizer);
    let authored_ids = first_prompt_ids(authored);
    let builtin_ids = first_prompt_ids(builtin);
    assert_eq!(authored_ids, vec![1, 2]);
    assert_eq!(builtin_ids, vec![15339, 1917]);
    assert_ne!(authored_ids, builtin_ids);
}

#[test]
fn offline_builtin_policy_refuses_a_non_builtin_encoding() {
    let env = HostEnvironment {
        tokenizer: crate::hosted::TokenizerPolicy::OfflineBuiltin {
            encoding: "org/model".into(),
        },
        ..HostEnvironment::default()
    };
    let result = prepare_with(&document(""), RunOverrides::default(), &env);
    assert!(
        matches!(result, Err(EmbedError::Unsupported { what, .. }) if what == "tokenizer policy")
    );
}

/// A credential that survives parsing must not reach an error raised by a
/// later preparation stage. The phase name carries the same literal as the
/// authored `api_key`, so the preflight message would otherwise echo it; the
/// whole preparation runs inside the credential scope the live paths use.
#[test]
fn secret_shaped_values_are_scrubbed_from_later_stage_errors() {
    const SECRET: &str = "sk-planted-secret-123456";
    let text = format!(
        "schemaVersion: \"2.0\"\n\
benchmark:\n\
\x20 model: mock-model\n\
\x20 endpoint:\n\
\x20   type: chat\n\
\x20   url: http://127.0.0.1:8000\n\
\x20   api_key: \"{SECRET}\"\n\
\x20 tokenizer: {{name: builtin}}\n\
\x20 dataset: {{type: synthetic, entries: 4, prompts: {{isl: 8, osl: 4}}}}\n\
\x20 phases: {{name: \"{SECRET}\", type: concurrency, concurrency: 1, prefill_concurrency: 2}}\n"
    );
    let error = prepare_text(&text)
        .err()
        .expect("prefill_concurrency without streaming is refused after the parse");
    let rendered = error_chain(&error);
    assert!(
        !rendered.contains(SECRET),
        "the authored credential leaked into the error: {rendered}"
    );
    assert!(
        rendered.contains("prefill_concurrency"),
        "the test must fail at the later-stage preflight, not earlier: {rendered}"
    );
    assert!(
        rendered.contains("redacted"),
        "the credential must be explicitly redacted: {rendered}"
    );
}

/// The random-seed and concurrency overrides are typed CLI-layer inputs: they
/// reach the resolved run and the summary instead of being ignored.
#[test]
fn typed_overrides_reach_the_resolved_run() {
    let prepared = prepare_with(
        &document(""),
        RunOverrides {
            random_seed: Some(4242),
            concurrency: Some(std::num::NonZeroUsize::new(7).expect("nonzero")),
            ..RunOverrides::default()
        },
        &HostEnvironment::default(),
    )
    .expect("prepare with typed overrides");
    assert_eq!(prepared.resolved_run().run.random_seed, Some(4242));
    assert_eq!(prepared.summary().provenance.seed, 4242);
    let concurrency = prepared
        .resolved_run()
        .run
        .cfg
        .phases
        .as_deref()
        .and_then(|phases| phases.first())
        .and_then(|phase| match phase.kind {
            aiperf_core::config::model::phase::PhaseKind::Concurrency { concurrency } => {
                Some(concurrency)
            }
            _ => None,
        })
        .expect("profiling phase is a concurrency phase");
    assert_eq!(concurrency, 7);
}

#[test]
fn authored_phase_request_sum_refuses_overflow_and_keeps_exact_counts() {
    let phase = |name, requests| json!({"name":name,"type":"concurrency","concurrency":1,"requests":requests});
    for (counts, expected) in [
        ([u64::MAX, 1], None),
        ([u64::MAX - 1, 1], Some(u64::MAX)),
        ([2, 3], Some(5)),
    ] {
        let mut doc = phase_count_document();
        // Native plan admission requires a profiling phase before the sum is checked.
        doc["benchmark"]["phases"] =
            json!([phase("warmup", counts[0]), phase("profiling", counts[1])]);
        let result = prepare_text(&doc.to_string());
        match expected {
            Some(total) => assert_eq!(result.unwrap().summary().requests, Some(total)),
            None => assert!(
                matches!(result.as_ref().err(), Some(EmbedError::Unsupported { what, why })
                    if what == "phases.requests" && why.contains("u64::MAX")),
                "unexpected overflow admission for {counts:?}: {:?}",
                result.as_ref().err()
            ),
        }
    }
}

fn phase_count_document() -> serde_json::Value {
    // JSON is also Config v2 authoring; avoid a second parser in this regression.
    json!({"schemaVersion":"2.0","benchmark":{
        "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"synthetic","entries":1,"prompts":{"isl":8,"osl":1}},
        "server_metrics":{"enabled":false}
    }})
}

fn inline_image_document(endpoint: &str, address: &str, prefetch: bool) -> String {
    json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model",
        "endpoint":{"type":endpoint,"url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential",
            "prefetchMediaUrls":prefetch,
            "records":[{"text":"hello","image":format!("{address}/asset.png"),"output_length":1}]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string()
}

fn assert_media_refusal(result: Result<crate::hosted::PreparedWorkload, EmbedError>) {
    let error = result.err().expect("hosted media must be refused");
    assert!(
        error_chain(&error).contains("requires file or network I/O"),
        "the refusal did not come from the hosted resolver: {error:?}"
    );
}

/// A URL nothing serves. The hosted resolver refuses the value before any
/// client or socket is built, so the port is never contacted; asserting that
/// absence through a counting listener would race the accept loop and prove
/// nothing, so the refusal itself is the evidence.
const UNCONNECTED_MEDIA_URL: &str = "http://127.0.0.1:9";

#[test]
fn authored_prefetch_policy_is_refused_at_resolution() {
    let text = inline_image_document("chat", UNCONNECTED_MEDIA_URL, true);
    let env = HostEnvironment {
        offline: false,
        ..HostEnvironment::default()
    };
    assert_media_refusal(prepare_with(&text, RunOverrides::default(), &env));
}

#[test]
fn endpoint_driven_media_is_refused_at_resolution() {
    let text = inline_image_document("ollama_chat", UNCONNECTED_MEDIA_URL, false);
    let env = HostEnvironment {
        offline: false,
        ..HostEnvironment::default()
    };
    assert_media_refusal(prepare_with(&text, RunOverrides::default(), &env));
}

#[test]
fn inline_media_endpoint_refuses_a_local_value_without_reading_it() {
    let text = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model","endpoint":{"type":"ollama_chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential",
            "records":[{"text":"hello","image":"/not/read/hosted-local-image.png","output_length":1}]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let error = prepare_text(&text)
        .err()
        .expect("an inline-media endpoint must not reroute a local value to a file read");
    let chain = error_chain(&error);
    assert!(
        chain.contains("requires file or network I/O"),
        "the refusal did not come from the hosted resolver: {chain}"
    );
    assert!(
        !chain.contains("failed to read media file"),
        "the default local media reader ran: {chain}"
    );
}

#[test]
fn media_free_configuration_naming_a_prefetch_policy_is_not_refused() {
    let text = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model","endpoint":{"type":"ollama_chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential",
            "prefetchMediaUrls":true,
            "records":[{"text":"hello","output_length":1}]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let prepared = prepare_text(&text)
        .expect("a media-free configuration performs no media I/O, whatever resolver it selected");
    assert!(prepared.summary().media_kinds.is_empty());
}

#[test]
fn inner_file_media_is_refused_without_reading_its_local_reference() {
    for (format, records) in [
        (
            "single_turn",
            json!([{"text":"hello","image":"/not/read/hosted-image.png","output_length":1}]),
        ),
        (
            "multi_turn",
            json!([{"session_id":"s","turns":[{"text":"hello","video":"/not/read/hosted-video.mp4","output_length":1}]}]),
        ),
    ] {
        let text = json!({"schemaVersion":"2.0", "benchmark":{
            "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
            "tokenizer":{"name":"builtin"},
            "dataset":{"type":"file","format":format,"sampling":"sequential","records":records},
            "phases":{"type":"concurrency","concurrency":1,"requests":1}
        }})
        .to_string();
        let error = prepare_text(&text)
            .err()
            .expect("inner-file media must fail before local media I/O");
        assert!(
            error_chain(&error).contains("requires file or network I/O"),
            "the refusal did not come from the hosted resolver: {error:?}"
        );
        assert!(
            !error_chain(&error).contains("failed to read media file"),
            "the local media resolver ran: {error:?}"
        );
    }
}

#[test]
fn single_turn_metadata_image_requires_the_extra_extension_map() {
    let mut config = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential",
            "records":[{"text":"hello","metadata":{"image":"cover-label"},"output_length":1}]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }});
    let error = prepare_text(&config.to_string())
        .err()
        .expect("top-level metadata is an unsupported authored row field");
    let chain = error_chain(&error);
    assert!(
        chain.contains("unknown dataset row field") && chain.contains("metadata"),
        "{chain}"
    );

    let row = &mut config["benchmark"]["dataset"]["records"][0];
    let metadata = row.as_object_mut().unwrap().remove("metadata").unwrap();
    row["extra"] = json!({"metadata": metadata});
    let prepared =
        prepare_text(&config.to_string()).expect("metadata in extra is not loader-consumed media");
    assert!(!first_prompt_ids(prepared).is_empty());
}

#[test]
fn single_turn_top_level_image_is_the_actual_media_positive_control() {
    let text = json!({"schemaVersion":"2.0", "benchmark":{
        "model":"mock-model","endpoint":{"type":"chat","url":"http://127.0.0.1:9"},
        "tokenizer":{"name":"builtin"},
        "dataset":{"type":"file","format":"single_turn","sampling":"sequential",
            "records":[{"text":"hello","image":"cover-label","output_length":1}]},
        "phases":{"type":"concurrency","concurrency":1,"requests":1}
    }})
    .to_string();
    let error = prepare_text(&text)
        .err()
        .expect("the loader-consumed top-level image must be refused");
    assert_media_refusal(Err(error));
}

#[test]
fn safe_path_free_synthetic_workload_survives_inline_media_endpoint_policy() {
    let text = document("").replace("type: chat", "type: ollama_chat");
    let prepared = prepare_text(&text).expect("media-free synthetic input performs no media I/O");
    assert!(prepared.summary().media_kinds.is_empty());
    assert_eq!(prepared.summary().prompt_tokens, 32);
}

#[cfg(unix)]
#[test]
fn file_backed_local_media_is_refused_before_media_read() {
    let root = trusted_tempdir();
    let dataset = root.path().join("rows.jsonl");
    // A real, readable file, so a regression that hands the value to the local
    // reader fails the assertions below instead of blocking a `/dev/zero` read
    // forever and wedging the harness.
    let media = root.path().join("image.png");
    std::fs::write(&media, b"\x89PNG\r\n\x1a\nprobe").unwrap();
    let row = json!({"text":"x","image":media.to_string_lossy()}).to_string();
    std::fs::write(&dataset, format!("{row}\n")).unwrap();
    let text = document("").replace(
        "dataset: {type: synthetic, entries: 4, prompts: {isl: 8, osl: 4}}",
        &format!(
            "dataset: {{type: file, format: single_turn, path: {}, sampling: sequential, options: {{}}}}",
            dataset.display()
        ),
    );
    let error = prepare_text(&text)
        .err()
        .expect("the hosted resolver must reject the file-backed media path");
    let chain = error_chain(&error);
    assert!(
        chain.contains("requires file or network I/O"),
        "the refusal did not come from the hosted resolver: {chain}"
    );
    assert!(
        !chain.contains("failed to read media file"),
        "the default local media reader ran: {chain}"
    );
}
