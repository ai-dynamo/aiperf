// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-only acquisition never fetches a direct URL dataset source.
//!
//! A `DatasetSource::Url` body has no verified cache identity, so
//! [`AcquisitionPolicy::CacheOnly`] must refuse it at every loader that would
//! fetch it — even when no offline precheck ran first. Each production seam is
//! driven with the real HTTP fetcher against a loopback origin that counts
//! accepted TCP connections: the negative proof is that the origin accepts
//! **zero** connections, and the same origin then serves a native load, so the
//! zero is not an unreachable-origin artifact. The cached positive proves the
//! guard does not break what cache-only acquisition legitimately serves: a
//! pinned Hugging Face revision whose metadata and shard are in the hub cache,
//! and a local file.
//!
//! Every test mutates process-global environment (`HF_ENDPOINT`, the dataset
//! cache root), so each runs in a fresh child process through
//! [`aiperf_test_support::isolation::ran_in_child`]. The origin, isolation and
//! cache helpers are shared with the ASR suite in `support/cache_only_origin.rs`.

use std::path::PathBuf;
use std::sync::Arc;

use aiperf_core::endpoints::TokenContextPolicy;
use aiperf_core::protocol::protocol_dto::ModelsSpec;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::fetch::HttpDatasetFetcher;
use aiperf_workloads::dataset::huggingface::{
    load_public_rows, load_public_rows_capped, load_raw_documents, load_raw_rows,
};
use aiperf_workloads::dataset::loader::{AcquisitionPolicy, DatasetSource, LoadConfig};
use aiperf_workloads::input::dataset_builders::{build_public_dataset, builtin_dataset_formats};
use aiperf_workloads::input::dataset_input::PublicDatasetSpec;
use aiperf_workloads::input::graph_input::{
    BuiltinRunnerGraphInputAdapterResolver, GraphInputAdapterResolver, GraphInputContext,
};
use serde_json::{Value, json};

use super::cache_only_origin::{
    COMMIT, CountingOrigin, bind_origin, cache_only, cached_files, isolated, runtime, warm_revision,
};

/// A whole-document ShareGPT body; every origin path serves it.
const SHAREGPT_BODY: &[u8] =
    br#"[{"conversations":[{"from":"human","value":"hi"},{"from":"gpt","value":"hello"}]}]"#;

/// A URL load under `acquisition`, through the real HTTP fetcher.
fn url_load(
    url: &str,
    acquisition: &AcquisitionPolicy,
    http_cache: &std::path::Path,
) -> LoadConfig {
    let mut config = LoadConfig::new(DatasetSource::Url(url.to_owned()));
    config.fetcher = Arc::new(HttpDatasetFetcher::new(http_cache));
    config.bearer_token = None;
    config.acquisition = acquisition.clone();
    config
}

/// A direct loader's refusal is a validation error carrying the cache-only
/// URL diagnostic; a change of variant is caught, not only of wording.
fn assert_direct_cache_only_refusal(seam: &str, error: DatasetError) {
    assert!(
        matches!(error, DatasetError::Validation(_)),
        "{seam}: expected a validation refusal, got: {error:?}"
    );
    assert_cache_only_refusal(seam, error);
}

fn assert_cache_only_refusal(seam: &str, error: impl std::fmt::Display) {
    let message = error.to_string();
    assert!(
        message.contains("cache-only acquisition policy") && message.contains("URL dataset"),
        "{seam}: expected the cache-only URL refusal, got: {message}"
    );
}

/// Build one public dataset of `format` from `url` under `acquisition`.
async fn build_public(
    format: &str,
    url: &str,
    acquisition: &AcquisitionPolicy,
) -> anyhow::Result<()> {
    let registry = builtin_dataset_formats();
    let models: ModelsSpec = serde_json::from_value(json!({
        "strategy": "round_robin",
        "items": [{"name": "mock-model"}]
    }))?;
    let spec: PublicDatasetSpec = serde_json::from_value(json!({
        "name": "cache-only-url",
        "format": format,
        "source": {"type": "url", "url": url}
    }))?;
    let tokenizer = TiktokenTokenizer::builtin();
    build_public_dataset(
        &registry,
        &spec,
        &models,
        RngRoot::new(Some(17)),
        &tokenizer,
        false,
        false,
        TokenContextPolicy::None,
        false,
        None,
        None,
        None,
        acquisition,
    )
    .await?;
    Ok(())
}

async fn load_graph_public(
    format: &str,
    url: String,
    acquisition: AcquisitionPolicy,
) -> anyhow::Result<()> {
    let input = serde_json::value::to_raw_value(&json!({
        "type": "public",
        "name": format!("cache-only-{format}"),
        "format": format,
        "sampling": "sequential",
        "source": {"type": "url", "url": url}
    }))?;
    let resolver = BuiltinRunnerGraphInputAdapterResolver::with_acquisition(acquisition);
    let tokenizer = TiktokenTokenizer::builtin();
    let context = GraphInputContext {
        tokenizer: &tokenizer,
        run_random_seed: Some(42),
        load_timing: None,
    };
    resolver.load(&input, &context).await?;
    Ok(())
}

/// Every seam that fetches a direct URL source refuses it under a cache-only
/// policy and opens no connection to the origin — not even when the fetcher's
/// own response cache already holds the body. The origin is then proven
/// reachable by a native load.
#[test]
fn cache_only_direct_url_sources_never_reach_the_origin() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_direct_url_sources_never_reach_the_origin"
    )) {
        return;
    }
    // The environment lock is held by this synchronous frame, never across an
    // await inside the runtime.
    let _lock = env_lock();
    let root = tempfile::tempdir().expect("cache root");
    let _cache = EnvVarRestore::set("AIPERF_DATASET_CACHE_DIR", root.path().join("dataset"));
    let listener = bind_origin();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(direct_url_sources_never_reach_the_origin(
        root.path(),
        listener,
    ));
}

async fn direct_url_sources_never_reach_the_origin(
    root: &std::path::Path,
    listener: std::net::TcpListener,
) {
    let origin = CountingOrigin::start(listener, SHAREGPT_BODY.to_vec()).await;
    let policy = cache_only(root);
    let http = root.join("http");

    // The reported seam: the raw-document reader's direct URL arm.
    let url = origin.url("/sharegpt.json");
    assert_direct_cache_only_refusal(
        "load_raw_documents",
        load_raw_documents(&url_load(&url, &policy, &http))
            .await
            .expect_err("a cache-only raw-document URL load is refused"),
    );
    // The shared row reader's whole fetch and its capped `.json` prefix read.
    assert_direct_cache_only_refusal(
        "load_raw_rows",
        load_raw_rows(&url_load(&url, &policy, &http))
            .await
            .expect_err("a cache-only raw-row URL load is refused"),
    );
    assert_direct_cache_only_refusal(
        "load_public_rows",
        load_public_rows(&url_load(&url, &policy, &http))
            .await
            .expect_err("a cache-only public-row URL load is refused"),
    );
    let mut capped = url_load(&url, &policy, &http);
    capped.max_rows = Some(1);
    assert_direct_cache_only_refusal(
        "load_public_rows_capped (prefix read)",
        load_public_rows_capped(&capped)
            .await
            .expect_err("a cache-only capped URL load is refused"),
    );
    // The production builders, with no offline precheck in front of them.
    // `spec_bench` on a line-delimited URL takes its own typed URL reader
    // rather than the shared row reader.
    for (format, path) in [
        ("sharegpt", "/sharegpt.json"),
        ("spec_bench", "/spec_bench.jsonl"),
    ] {
        assert_cache_only_refusal(
            format,
            format!(
                "{:#}",
                build_public(format, &origin.url(path), &policy)
                    .await
                    .expect_err("a cache-only public URL dataset is refused")
            ),
        );
    }
    for (format, path) in [
        ("dag_jsonl", "/small.dag.jsonl"),
        ("weka_trace", "/trace.jsonl"),
    ] {
        assert_cache_only_refusal(
            format,
            format!(
                "{:#}",
                load_graph_public(format, origin.url(path), policy.clone())
                    .await
                    .expect_err("a cache-only graph URL source is refused")
            ),
        );
    }
    assert_eq!(
        origin.accepted(),
        0,
        "cache-only acquisition opened a connection to the origin"
    );
    assert_eq!(
        cached_files(&http),
        0,
        "a refused cache-only load wrote the fetcher's response cache"
    );

    // A native load of the same URL reaches the same origin, so the zero above
    // is the guard and not an unreachable origin. It also leaves the body in
    // the fetcher's response cache, which a cache-only load still refuses: an
    // unpinned URL body is not a verified cache.
    let native = AcquisitionPolicy::default();
    let documents = load_raw_documents(&url_load(&url, &native, &http))
        .await
        .expect("a native URL load fetches the origin");
    assert_eq!(documents.len(), 1);
    let reached = origin.accepted();
    assert!(reached >= 1, "the native load must reach the origin");
    assert!(
        cached_files(&http) > 0,
        "the native load must leave the body in the fetcher's response cache"
    );
    assert_direct_cache_only_refusal(
        "load_raw_documents after a native fetch",
        load_raw_documents(&url_load(&url, &policy, &http))
            .await
            .expect_err("a cached URL body is still refused under cache-only"),
    );
    assert_eq!(
        origin.finish().await,
        reached,
        "the cache-only reload opened a connection to the origin"
    );
}

/// The guard leaves what cache-only acquisition legitimately serves intact: a
/// pinned, cached Hugging Face revision loads through both raw readers and the
/// public row reader, and a local file loads, all with the Hub API
/// endpoint pointed at a counting origin that accepts zero connections.
#[test]
fn cache_only_still_serves_pinned_hf_caches_and_local_files() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_still_serves_pinned_hf_caches_and_local_files"
    )) {
        return;
    }
    let _lock = env_lock();
    let root = tempfile::tempdir().expect("cache root");
    let _cache = EnvVarRestore::set("AIPERF_DATASET_CACHE_DIR", root.path().join("dataset"));
    let listener = bind_origin();
    let address = listener.local_addr().expect("origin address");
    // Hub API and resolve requests (the artifact route) are resolved through
    // `HF_ENDPOINT`, so they would land on the counting origin. The Dataset
    // Viewer host is fixed and is not observed here; cache-only acquisition
    // never selects that route (`resolve_hf_acquisition_route`).
    let _endpoint = EnvVarRestore::set("HF_ENDPOINT", format!("http://{address}"));
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(pinned_hf_caches_and_local_files_load(root.path(), listener));
}

async fn pinned_hf_caches_and_local_files_load(
    root: &std::path::Path,
    listener: std::net::TcpListener,
) {
    let origin = CountingOrigin::start(listener, SHAREGPT_BODY.to_vec()).await;
    let hub = root.join("hub");
    let http = root.join("http");
    let fetcher = Arc::new(HttpDatasetFetcher::new(&http));
    let body = b"{\"text\": \"a\"}\n{\"text\": \"b\"}\n";
    let policy = cache_only(root);
    // Matching coordinates and a valid checksummed metadata entry from another
    // authority must not satisfy this policy's cache-only acquisition.
    warm_revision("https://huggingface.co", &hub, &fetcher, "org/corpus", body);
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "org/corpus".into(),
        config: "default".into(),
        split: "train".into(),
        revision: Some(COMMIT.into()),
        max_rows: None,
    });
    config.fetcher = fetcher.clone();
    config.bearer_token = None;
    config.acquisition = policy.clone();

    let error = load_raw_documents(&config)
        .await
        .expect_err("another authority's metadata cannot authorize cached shards");
    assert!(
        matches!(&error, DatasetError::Validation(message) if message.contains(
            "revision metadata is not present in the verified acquisition cache"
        )),
        "expected the policy authority's metadata miss, got: {error:?}"
    );
    assert_eq!(origin.accepted(), 0, "a metadata miss must not fetch");
    warm_revision(policy.hf_endpoint(), &hub, &fetcher, "org/corpus", body);

    let documents = load_raw_documents(&config)
        .await
        .expect("a cached pinned revision serves raw documents under cache-only");
    let wires: Vec<Value> = documents
        .iter()
        .map(|document| serde_json::from_slice(document.wire.as_ref()).unwrap())
        .collect();
    assert_eq!(wires, [json!({"text": "a"}), json!({"text": "b"})]);
    let rows = load_raw_rows(&config)
        .await
        .expect("a cached pinned revision serves raw rows under cache-only");
    assert_eq!(rows.len(), 2);
    let rows = load_public_rows(&config)
        .await
        .expect("a cached pinned revision serves public rows under cache-only");
    let texts: Vec<_> = rows.iter().map(|row| row.value["text"].clone()).collect();
    assert_eq!(texts, [json!("a"), json!("b")]);

    // A local file is not a network acquisition; the guard leaves it alone.
    let local: PathBuf = root.join("local.jsonl");
    std::fs::write(&local, body).unwrap();
    let mut file = LoadConfig::new(DatasetSource::Path(local));
    file.acquisition = policy;
    assert_eq!(
        load_raw_documents(&file)
            .await
            .expect("a local file loads under cache-only")
            .len(),
        2
    );

    assert_eq!(
        origin.finish().await,
        0,
        "cache-only acquisition of cached sources reached the Hub API endpoint"
    );
}
