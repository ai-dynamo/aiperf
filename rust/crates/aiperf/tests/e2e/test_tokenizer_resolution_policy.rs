// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Tokenizer resolution policy against a deterministic fake Hugging Face Hub.
//!
//! `aiperf profile` resolves a short tokenizer name through the Hub search the
//! way the Python implementation's `resolve_alias` does, downloads the pinned
//! revision's complete tokenizer artifact set (never weights), and warns — never
//! silently accepts — when `trust_remote_code` is requested or a repository
//! declares custom tokenizer code the native tokenizer cannot execute.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;
use axum::Json;
use axum::Router;
use axum::http::StatusCode;
use axum::routing::get;
use serde_json::json;
use std::path::Path;

const COMMIT: &str = "1454145414541454145414541454145414541454";
const TOKENIZER_JSON: &str =
    include_str!("../../fixtures/random_range_tokenizer_zero_special/tokenizer.json");

/// Serve `router` on an ephemeral loopback port and return its base URL.
async fn serve(router: Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    format!("http://{address}")
}

/// Every regular file beneath `root`, relative to it, sorted.
fn files_under(root: &Path) -> Vec<String> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in std::fs::read_dir(&directory)
            .into_iter()
            .flatten()
            .flatten()
        {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                found.push(path.strip_prefix(root).unwrap().display().to_string());
            }
        }
    }
    found.sort();
    found
}

fn profile_args(mock_url: &str, tokenizer: &str) -> String {
    format!(
        "--model {DEFAULT_MODEL} \
         --url {mock_url} \
         --endpoint-type chat \
         --tokenizer {tokenizer} \
         --tokenizer-revision locked \
         --tokenizer-trust-remote-code \
         --use-server-token-count \
         --request-count 2 \
         --concurrency 1 \
         --ui none"
    )
}

// Multi-threaded: the profile run blocks this thread while the fake Hub,
// served on the same runtime, must keep answering.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_short_tokenizer_name_resolves_by_hub_search_and_fetches_revision_artifacts() {
    let metadata = json!({
        "sha": COMMIT,
        "siblings": [
            {"rfilename": "tokenizer.json"},
            {"rfilename": "tokenizer_config.json"},
            {"rfilename": "chat_template.jinja"},
            {"rfilename": "model.safetensors"},
            {"rfilename": "README.md"}
        ]
    });
    let hub = serve(
        Router::new()
            // The direct lookup of the short name 404s (no route), so the
            // resolver searches; the unique `/tokres-alias` suffix match wins
            // over the more-downloaded non-matching repository.
            .route(
                "/api/models",
                get(|| async {
                    Json(json!([
                        {"id": "someone/tokres-alias-extended", "downloads": 100},
                        {"id": "fixture/tokres-alias", "downloads": 3}
                    ]))
                }),
            )
            .route(
                "/api/models/fixture/tokres-alias/revision/locked",
                get(move || {
                    let metadata = metadata.clone();
                    async move { Json(metadata) }
                }),
            )
            .route(
                &format!("/fixture/tokres-alias/resolve/{COMMIT}/tokenizer.json"),
                get(|| async { TOKENIZER_JSON }),
            )
            .route(
                &format!("/fixture/tokres-alias/resolve/{COMMIT}/tokenizer_config.json"),
                get(|| async {
                    Json(json!({
                        "auto_map": {
                            "AutoTokenizer": ["tokenization_fixture.FixtureTokenizer", null]
                        }
                    }))
                }),
            )
            .route(
                &format!("/fixture/tokres-alias/resolve/{COMMIT}/chat_template.jinja"),
                get(|| async { "{{ messages[0]['content'] }}" }),
            ),
    )
    .await;

    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        ..Default::default()
    })
    .await;
    let cache = tempfile::tempdir().unwrap();
    let hub_cache = tempfile::tempdir().unwrap();
    let r = h.run_env(
        &profile_args(&h.mock.url, "tokres-alias"),
        &[
            ("HF_ENDPOINT", hub.as_str()),
            ("AIPERF_CACHE_DIR", cache.path().to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.path().to_str().unwrap()),
            ("HF_HUB_OFFLINE", ""),
            ("TRANSFORMERS_OFFLINE", ""),
        ],
    );
    assert!(
        r.success(),
        "aiperf profile failed\nstdout={}\nstderr={}",
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count(), 2.0);

    // trust_remote_code is never silently accepted, and the repository's
    // declared custom tokenizer class is named.
    let output = r.output();
    assert!(
        output.contains("trust_remote_code=true cannot be honored"),
        "output={output}"
    );
    assert!(
        output.contains("declares custom tokenizer code")
            && output.contains("tokenization_fixture.FixtureTokenizer"),
        "output={output}"
    );

    // The pinned revision's listed tokenizer artifacts are on disk; weights
    // and repository documentation never are.
    let files = files_under(&cache.path().join("tokenizers-rust"));
    for artifact in [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ] {
        assert!(
            files
                .iter()
                .any(|file| Path::new(file).file_name().unwrap() == artifact),
            "{artifact} missing from the tokenizer cache: {files:?}"
        );
    }
    for excluded in ["model.safetensors", "README.md"] {
        assert!(
            !files
                .iter()
                .any(|file| Path::new(file).file_name().unwrap() == excluded),
            "{excluded} must never be fetched: {files:?}"
        );
    }
    // Offline, the same short name and pinned revision load from the
    // completed AIPerf cache with the Hub unreachable; the hub cache holds no
    // snapshot, so nothing else could serve it.
    let offline = h.run_env_in(
        &profile_args(&h.mock.url, "tokres-alias"),
        "offline",
        &[
            ("HF_ENDPOINT", "http://127.0.0.1:9"),
            ("AIPERF_CACHE_DIR", cache.path().to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.path().to_str().unwrap()),
            ("HF_HUB_OFFLINE", "1"),
        ],
    );
    assert!(
        offline.success(),
        "offline pinned-revision run failed\nstdout={}\nstderr={}",
        offline.stdout,
        offline.stderr
    );
    assert_eq!(offline.artifacts.request_count(), 2.0);
    // The oracle's validation line names the recorded alias resolution; the
    // empty hub cache asserted below proves it came from the AIPerf cache.
    let console = format!("{}\n{}", offline.stdout, offline.stderr);
    assert!(
        console.contains("[OK] Tokenizer fixture/tokres-alias detected for tokres-alias")
            && console.contains("HF offline mode already set, skipping cache warming"),
        "console={console}"
    );
    assert!(
        std::fs::read_dir(hub_cache.path())
            .unwrap()
            .next()
            .is_none(),
        "the hub cache must stay empty"
    );
}

// Multi-threaded: the profile run blocks this thread while the fake Hub,
// served on the same runtime, must keep answering.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_ambiguous_tokenizer_name_fails_with_ranked_suggestions() {
    let hub = serve(Router::new().route(
        "/api/models",
        get(|| async {
            Json(json!([
                {"id": "a/tokres-ambiguous-7b", "downloads": 1},
                {"id": "b/tokres-ambiguous-70b", "downloads": 50},
                {"id": "c/tokres-ambiguous-chat", "downloads": 20}
            ]))
        }),
    ))
    .await;

    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        ..Default::default()
    })
    .await;
    let cache = tempfile::tempdir().unwrap();
    let hub_cache = tempfile::tempdir().unwrap();
    let r = h.run_env(
        &profile_args(&h.mock.url, "tokres-ambiguous"),
        &[
            ("HF_ENDPOINT", hub.as_str()),
            ("AIPERF_CACHE_DIR", cache.path().to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.path().to_str().unwrap()),
            ("HF_HUB_OFFLINE", ""),
            ("TRANSFORMERS_OFFLINE", ""),
        ],
    );
    assert!(!r.success(), "an ambiguous tokenizer name must not guess");
    let output = format!("{}\n{}", r.stdout, r.stderr);
    // The oracle's `display_tokenizer_ambiguous_name` panel: the ranked Hub
    // matches and the two fixes, not a bare error line.
    assert!(
        output.contains("Ambiguous Tokenizer Name"),
        "output={output}"
    );
    assert!(
        output.contains("'tokres-ambiguous' matched multiple HuggingFace tokenizers"),
        "output={output}"
    );
    for suggestion in [
        "b/tokres-ambiguous-70b",
        "c/tokres-ambiguous-chat",
        "a/tokres-ambiguous-7b",
    ] {
        assert!(
            output.contains(suggestion),
            "{suggestion} missing from output={output}"
        );
    }
    assert!(
        output.contains("Specify explicitly: --tokenizer b/tokres-ambiguous-70b"),
        "output={output}"
    );
    assert!(
        output.contains("Skip tokenizer (non-synthetic data only): --use-server-token-count"),
        "output={output}"
    );
    // The tokenizer diagnostic is displayed once, as its own panel, and is not
    // repeated inside the generic exit-errors panel.
    assert!(
        !output.contains("AIPerf System Exit Errors"),
        "output={output}"
    );
}

// Multi-threaded: the profile run blocks this thread while the fake Hub,
// served on the same runtime, must keep answering.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_gated_tokenizer_repository_prints_the_guidance_panel() {
    // The direct lookup succeeds, so alias resolution keeps the name; the
    // revision metadata answers 403, which the oracle reports as a gated
    // repository.
    let hub = serve(
        Router::new()
            .route(
                "/api/models/fixture/tokres-gated",
                get(|| async { Json(json!({"id": "fixture/tokres-gated"})) }),
            )
            .route(
                "/api/models/fixture/tokres-gated/revision/locked",
                get(|| async { (StatusCode::FORBIDDEN, "gated repo") }),
            ),
    )
    .await;

    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        ..Default::default()
    })
    .await;
    let cache = tempfile::tempdir().unwrap();
    let hub_cache = tempfile::tempdir().unwrap();
    let r = h.run_env(
        &profile_args(&h.mock.url, "fixture/tokres-gated"),
        &[
            ("HF_ENDPOINT", hub.as_str()),
            ("AIPERF_CACHE_DIR", cache.path().to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.path().to_str().unwrap()),
            ("HF_HUB_OFFLINE", ""),
            ("TRANSFORMERS_OFFLINE", ""),
        ],
    );
    assert!(
        !r.success(),
        "a gated tokenizer repository must fail the run"
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    // The oracle's `display_tokenizer_validation_error` panel for
    // `GatedRepoError`.
    assert!(output.contains("Gated Repository"), "output={output}");
    assert!(
        output.contains("Failed to load tokenizer 'fixture/tokres-gated'"),
        "output={output}"
    );
    assert!(
        output.contains("Possible Causes:") && output.contains("Investigation Steps:"),
        "output={output}"
    );
    assert!(
        output.contains("Accept terms, then: hf auth login"),
        "output={output}"
    );
    assert!(
        output.contains("Skip tokenizer (non-synthetic data only): --use-server-token-count"),
        "output={output}"
    );
    assert!(
        !output.contains("AIPerf System Exit Errors"),
        "the tokenizer diagnostic must not also print the exit-errors panel: output={output}"
    );
}

/// The authored tokenizer is fetched into the cache before the first inference
/// request is dispatched.
///
/// This is the native counterpart of Python's `_prefetch_tokenizers` step: the
/// resolver downloads the artifact set while the engine prepares the run, so
/// the cache is warm before requests flow. What this test observes is that
/// ordering and nothing finer — the fake Hub records how many inference
/// requests the mock target had already received when it handed over
/// `tokenizer.json`, and that count must be zero. Preparation-before-launch is
/// established by the resolver's call site, not by this assertion: a per-worker
/// fetch that still preceded request 1 would pass here too.
// Multi-threaded: the profile run blocks this thread while the fake Hub, served
// on this runtime, must keep answering.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_tokenizer_is_fetched_into_the_cache_before_the_first_request() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use axum::body::Body;
    use axum::http::Request;
    use axum::middleware::{Next, from_fn};

    // Inference requests the mock target has already received.
    let served = Arc::new(AtomicUsize::new(0));
    // Requests already served when the Hub handed over `tokenizer.json`;
    // `usize::MAX` means the fetch never happened.
    let served_at_fetch = Arc::new(AtomicUsize::new(usize::MAX));

    let count_requests = served.clone();
    let mock = MockServer::start_with_router(
        MockServerConfig {
            fast: true,
            workers: 1,
            ..Default::default()
        },
        move |router, _| {
            let count_requests = count_requests.clone();
            router.layer(from_fn(move |request: Request<Body>, next: Next| {
                let count_requests = count_requests.clone();
                async move {
                    if request.uri().path().starts_with("/v1/chat/completions") {
                        count_requests.fetch_add(1, Ordering::SeqCst);
                    }
                    next.run(request).await
                }
            }))
        },
    );
    let h = AIPerfHarness {
        mock,
        artifact_dir: tempfile::tempdir().unwrap(),
    };

    let metadata = json!({
        "sha": COMMIT,
        "siblings": [
            {"rfilename": "tokenizer.json"},
            {"rfilename": "tokenizer_config.json"}
        ]
    });
    let record_fetch = served_at_fetch.clone();
    let served_now = served.clone();
    let hub = serve(
        Router::new()
            .route(
                "/api/models/fixture/tokres-prewarm/revision/locked",
                get(move || {
                    let metadata = metadata.clone();
                    async move { Json(metadata) }
                }),
            )
            .route(
                &format!("/fixture/tokres-prewarm/resolve/{COMMIT}/tokenizer.json"),
                get(move || {
                    let record_fetch = record_fetch.clone();
                    let served_now = served_now.clone();
                    async move {
                        record_fetch.store(served_now.load(Ordering::SeqCst), Ordering::SeqCst);
                        TOKENIZER_JSON
                    }
                }),
            )
            .route(
                &format!("/fixture/tokres-prewarm/resolve/{COMMIT}/tokenizer_config.json"),
                get(|| async { Json(json!({})) }),
            ),
    )
    .await;

    let cache = tempfile::tempdir().unwrap();
    let hub_cache = tempfile::tempdir().unwrap();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} \
             --url {} \
             --endpoint-type chat \
             --tokenizer fixture/tokres-prewarm \
             --tokenizer-revision locked \
             --use-server-token-count \
             --request-count 2 \
             --concurrency 1 \
             --ui none",
            h.mock.url
        ),
        &[
            ("HF_ENDPOINT", hub.as_str()),
            ("AIPERF_CACHE_DIR", cache.path().to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.path().to_str().unwrap()),
            ("HF_HUB_OFFLINE", ""),
            ("TRANSFORMERS_OFFLINE", ""),
        ],
    );
    assert!(
        r.success(),
        "aiperf profile failed\nstdout={}\nstderr={}",
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count(), 2.0);
    // Tie the middleware to the run the artifact already proves: a counter that
    // never saw the inference requests would make the ordering assertion below
    // pass vacuously.
    assert_eq!(
        served.load(Ordering::SeqCst),
        2,
        "the middleware never observed the run's inference requests"
    );

    let fetched_at = served_at_fetch.load(Ordering::SeqCst);
    assert_ne!(
        fetched_at,
        usize::MAX,
        "the tokenizer was never fetched from the Hub"
    );
    assert_eq!(
        fetched_at, 0,
        "the tokenizer was fetched only after {fetched_at} inference request(s) had been \
         received; preparation must warm the cache before any worker dispatches"
    );
}

// Multi-threaded to match the other cases; this one serves no fake Hub.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_offline_short_name_loads_the_cached_snapshot_without_network() {
    // Python offline parity: a bare name resolves to its single cached
    // `models--*--<name>` entry and loads the snapshot `refs/main` names, with
    // no Hub request (HF_ENDPOINT points at a closed port). The repository
    // declares custom tokenizer code and trust_remote_code is false, so the
    // warning states that Python would refuse it.
    let hub_cache = tempfile::tempdir().unwrap();
    let model = hub_cache.path().join("models--fixture--tokres-offline");
    let snapshot = model.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(&snapshot).unwrap();
    std::fs::create_dir_all(model.join("refs")).unwrap();
    std::fs::write(model.join("refs").join("main"), COMMIT).unwrap();
    std::fs::write(snapshot.join("tokenizer.json"), TOKENIZER_JSON).unwrap();
    std::fs::write(
        snapshot.join("tokenizer_config.json"),
        r#"{"auto_map":{"AutoTokenizer":"tokenization_fixture.FixtureTokenizer"}}"#,
    )
    .unwrap();

    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 1,
        ..Default::default()
    })
    .await;
    let cache = tempfile::tempdir().unwrap();
    let r = h.run_env(
        &format!(
            "--model {DEFAULT_MODEL} \
             --url {} \
             --endpoint-type chat \
             --tokenizer tokres-offline \
             --use-server-token-count \
             --request-count 2 \
             --concurrency 1 \
             --ui none",
            h.mock.url
        ),
        &[
            ("HF_ENDPOINT", "http://127.0.0.1:9"),
            ("AIPERF_CACHE_DIR", cache.path().to_str().unwrap()),
            ("HF_HUB_CACHE", hub_cache.path().to_str().unwrap()),
            ("HF_HUB_OFFLINE", "1"),
        ],
    );
    assert!(
        r.success(),
        "aiperf profile failed\nstdout={}\nstderr={}",
        r.stdout,
        r.stderr
    );
    assert_eq!(r.artifacts.request_count(), 2.0);
    let output = r.output();
    assert!(
        output.contains("Python implementation refuses")
            && output.contains("tokenization_fixture.FixtureTokenizer"),
        "output={output}"
    );
}
