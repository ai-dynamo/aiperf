// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hugging Face remote-reference resolution against a mocked Hub.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::Mutex;

use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::error::Result;
use aiperf_workloads::dataset::fetch::DatasetFetcher;
use aiperf_workloads::dataset::remote::resolve_with_fetcher_and_constraints;
use aiperf_workloads::dataset::remote::{ResolveConstraints, resolve_with_fetcher};
use async_trait::async_trait;
use bytes::Bytes;

const COMMIT: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
const TRACE: &str = "{\"timestamp\":0,\"input_length\":12,\"output_length\":3}\n";

fn trusted_tempdir() -> tempfile::TempDir {
    #[cfg(unix)]
    {
        let root = std::env::var_os("AIPERF_TEST_TEMP_ROOT")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/tmp"));
        let root = std::fs::canonicalize(root).unwrap();
        tempfile::tempdir_in(root).unwrap()
    }
    #[cfg(not(unix))]
    {
        tempfile::tempdir().unwrap()
    }
}

#[derive(Default)]
struct Hub {
    routes: BTreeMap<String, Bytes>,
    requests: Mutex<Vec<String>>,
    streaming: bool,
}

impl Hub {
    fn route(&mut self, url: String, body: impl Into<Bytes>) {
        self.routes.insert(url, body.into());
    }

    fn metadata(&mut self, siblings: serde_json::Value) {
        self.route(
            "https://hub.test/api/datasets/org/repo/revision/main?blobs=true".to_owned(),
            serde_json::json!({"sha": COMMIT, "siblings": siblings})
                .to_string()
                .into_bytes(),
        );
    }

    fn streaming() -> Self {
        Self {
            streaming: true,
            ..Self::default()
        }
    }
}

#[async_trait]
impl DatasetFetcher for Hub {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        self.fetch_uncached(url, None, None).await
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        _bearer_token: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.requests.lock().unwrap().push(url.to_owned());
        let bytes = self
            .routes
            .get(url)
            .cloned()
            .ok_or_else(|| DatasetError::HttpStatus {
                status: 404,
                message: format!("no mocked Hub route for {url}"),
                error_code: None,
                error_type: "NotFound".to_owned(),
                public_message: None,
            })?;
        if max_response_body_bytes.is_some_and(|limit| bytes.len() as u64 > limit) {
            return Err(DatasetError::ResponseBodyLimit(
                "mocked Hub response exceeds its request bound".to_owned(),
            ));
        }
        Ok(bytes)
    }

    fn allows_hf_hub_streaming(&self) -> bool {
        self.streaming
    }
}

fn isolate(cache: &std::path::Path) {
    let cache = cache.canonicalize().unwrap();
    // SAFETY: each test calls this only in its own isolated child process.
    unsafe {
        std::env::set_var("HF_ENDPOINT", "https://hub.test");
        std::env::set_var("AIPERF_DATASET_REMOTE_CACHE_DIR", cache);
    }
}

#[tokio::test]
async fn a_file_sidecar_and_data_share_one_immutable_commit() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_file_sidecar_and_data_share_one_immutable_commit"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "trace.jsonl"},
        {"rfilename": "trace.jsonl.aiperf.json"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl.aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}",
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
        TRACE,
    );

    let resolved = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, Arc::new(hub))
        .await
        .unwrap();

    assert_eq!(resolved.format.as_deref(), Some("mooncake_trace"));
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
    assert!(resolved.pinned_ref.contains(&format!("@{COMMIT}/")));
    assert!(!resolved.pinned_ref.contains("@main"));
    assert!(!resolved.data_is_dir);
}

#[tokio::test]
async fn single_file_planning_sniff_uses_the_datasets_route() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::single_file_planning_sniff_uses_the_datasets_route"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "trace.jsonl"},
        {"rfilename": "trace.jsonl.aiperf.json"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl.aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}",
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
        TRACE,
    );

    let hub = Arc::new(hub);
    let fetcher: Arc<dyn DatasetFetcher> = hub.clone();
    let resolved = resolve_with_fetcher_and_constraints(
        "hf://org/repo/trace.jsonl",
        None,
        fetcher,
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap();

    assert_eq!(resolved.prefix_first_record_has_timestamp, Some(true));
    let requests = hub.requests.lock().unwrap();
    assert!(requests.iter().any(|url| {
        url == &format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl")
    }));
    assert!(requests.iter().all(|url| {
        !url.contains("/org/repo/resolve/") || url.contains("/datasets/org/repo/resolve/")
    }));
}

#[tokio::test]
async fn an_expected_commit_mismatch_stops_after_one_revision_request() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::an_expected_commit_mismatch_stops_after_one_revision_request"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([{"rfilename": "trace.jsonl"}]));
    let expected = "b".repeat(40);
    let hub = Arc::new(hub);
    let fetcher: Arc<dyn DatasetFetcher> = hub.clone();
    let error = resolve_with_fetcher_and_constraints(
        "hf://org/repo/trace.jsonl",
        None,
        fetcher,
        ResolveConstraints {
            expected_version: Some(&expected),
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(
        error.kind,
        aiperf_workloads::dataset::remote::RemoteErrorKind::NotFound
    );
    assert_eq!(hub.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn injected_nested_directory_files_keep_their_repository_paths() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::injected_nested_directory_files_keep_their_repository_paths"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "aiperf.json"},
        {"rfilename": "traces/nested/data.jsonl"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"path\":\"traces\"}",
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/nested/data.jsonl"),
        TRACE,
    );
    let resolved = resolve_with_fetcher("hf://org/repo", None, Arc::new(hub))
        .await
        .unwrap();
    assert!(resolved.data_is_dir);
    assert_eq!(
        std::fs::read_to_string(resolved.local_path.join("nested/data.jsonl")).unwrap(),
        TRACE
    );
}

#[tokio::test]
async fn moving_main_online_then_offline_uses_only_the_remote_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::moving_main_online_then_offline_uses_only_the_remote_cache"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::streaming();
    hub.metadata(serde_json::json!([
        {"rfilename": "trace.jsonl"},
        {"rfilename": "trace.jsonl.aiperf.json"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl.aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}",
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
        TRACE,
    );
    let hub = Arc::new(hub);
    let online = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(&online.local_path).unwrap(), TRACE);
    let requests = hub.requests.lock().unwrap().len();

    // SAFETY: this test runs in an isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "1") };
    let offline = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(&offline.local_path).unwrap(), TRACE);
    assert_eq!(offline.resolved_version, COMMIT);
    assert_eq!(hub.requests.lock().unwrap().len(), requests);

    std::fs::write(&offline.local_path, b"corrupt").unwrap();
    let error = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap_err();
    assert_eq!(hub.requests.lock().unwrap().len(), requests);
    assert!(error.what.contains("cached") || error.what.contains("corrupt"));
}

#[tokio::test]
async fn a_second_endpoint_never_answers_from_the_first_endpoints_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_second_endpoint_never_answers_from_the_first_endpoints_cache"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::streaming();
    // The same repository, commit and path, served with different bytes by two
    // authorities: a cache identity that omits the endpoint would let the first
    // answer for the second.
    for (base, body) in [
        ("https://hub.test", TRACE),
        ("https://hub-b.test", "second\n"),
    ] {
        hub.route(
            format!("{base}/api/datasets/org/repo/revision/main?blobs=true"),
            serde_json::json!({"sha": COMMIT, "siblings": [{"rfilename": "trace.jsonl"}]})
                .to_string()
                .into_bytes(),
        );
        hub.route(
            format!("{base}/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
            body,
        );
    }
    let hub = Arc::new(hub);

    let first = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(&first.local_path).unwrap(), TRACE);

    let constraints = ResolveConstraints {
        hf_endpoint: Some("https://hub-b.test"),
        ..ResolveConstraints::default()
    };
    let second = resolve_with_fetcher_and_constraints(
        "hf://org/repo/trace.jsonl",
        None,
        hub.clone(),
        constraints,
    )
    .await
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(&second.local_path).unwrap(),
        "second\n",
        "the second endpoint must fetch its own bytes, not the first endpoint's"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn an_unsafe_cache_root_fails_before_any_hub_request() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::an_unsafe_cache_root_fails_before_any_hub_request"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    let real = temporary.path().join("real");
    let link = temporary.path().join("link");
    std::fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();
    // SAFETY: this test runs in an isolated child and preserves the linked root.
    unsafe {
        std::env::set_var("HF_ENDPOINT", "https://hub.test");
        std::env::set_var("AIPERF_DATASET_REMOTE_CACHE_DIR", &link);
    }
    let hub = Arc::new(Hub::default());
    let fetcher: Arc<dyn DatasetFetcher> = hub.clone();
    let error = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, fetcher)
        .await
        .unwrap_err();
    assert_eq!(
        error.kind,
        aiperf_workloads::dataset::remote::RemoteErrorKind::UnsafePath
    );
    assert!(hub.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn false_hf_offline_spelling_still_downloads_a_cold_file() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::false_hf_offline_spelling_still_downloads_a_cold_file"
        ),
        &[("HF_HUB_OFFLINE", Some("0"))],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([{"rfilename": "trace.jsonl"}]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
        TRACE,
    );
    let resolved = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, Arc::new(hub))
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
}

#[tokio::test]
async fn a_root_manifest_and_its_target_share_one_immutable_commit() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_root_manifest_and_its_target_share_one_immutable_commit"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "aiperf.json"},
        {"rfilename": "traces/data.jsonl"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"path\":\"traces/data.jsonl\"}",
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/data.jsonl"),
        TRACE,
    );

    hub.route(
        format!("https://hub.test/api/datasets/org/repo/revision/{COMMIT}?blobs=true"),
        serde_json::json!({"sha": COMMIT, "siblings": [
            {"rfilename": "aiperf.json"}, {"rfilename": "traces/data.jsonl"}
        ]})
        .to_string()
        .into_bytes(),
    );
    let hub = Arc::new(hub);
    let resolved = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap();

    assert_eq!(resolved.format.as_deref(), Some("mooncake_trace"));
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
    // The pin names the authored repository root at the immutable commit, so
    // resolving it again rereads the same root manifest rather than bypassing
    // it through the manifest-selected target.
    assert_eq!(
        resolved.pinned_ref,
        format!("hf://datasets/org/repo@{COMMIT}")
    );
    let reparsed = aiperf_workloads::dataset::remote::RemoteRef::parse(&resolved.pinned_ref)
        .expect("emitted canonical pin parses");
    assert_eq!(reparsed.canonical(), resolved.pinned_ref);
    let mismatch = resolve_with_fetcher(&resolved.pinned_ref, Some("single_turn"), hub)
        .await
        .expect_err("re-resolving the authored root must retain its manifest format contract");
    assert!(mismatch.to_string().contains("format"), "{mismatch}");
}

#[tokio::test]
async fn root_manifest_and_data_roundtrip_offline_without_hub_requests() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::root_manifest_and_data_roundtrip_offline_without_hub_requests"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "aiperf.json"},
        {"rfilename": "traces/data.jsonl"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"path\":\"traces/data.jsonl\"}",
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/data.jsonl"),
        TRACE,
    );
    let hub = Arc::new(hub);
    let online = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap();
    let requests = hub.requests.lock().unwrap().len();

    // SAFETY: this test runs in an isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "yes") };
    let offline = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(offline.manifest_sha256, online.manifest_sha256);
    assert_eq!(std::fs::read_to_string(offline.local_path).unwrap(), TRACE);
    assert_eq!(hub.requests.lock().unwrap().len(), requests);
}

#[tokio::test]
async fn sibling_manifest_files_roundtrip_offline_independently() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::sibling_manifest_files_roundtrip_offline_independently"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "aiperf.json"},
        {"rfilename": "traces/a.jsonl"},
        {"rfilename": "traces/b.jsonl"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"path\":\"traces\"}",
    );
    for name in ["a.jsonl", "b.jsonl"] {
        hub.route(
            format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/{name}"),
            TRACE,
        );
    }
    let hub = Arc::new(hub);
    let online = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap();
    assert!(online.data_is_dir);
    let requests = hub.requests.lock().unwrap().len();

    // SAFETY: this test runs in an isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "true") };
    let offline = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(offline.manifest_sha256, online.manifest_sha256);
    assert_eq!(offline.files.len(), 2);
    for name in ["a.jsonl", "b.jsonl"] {
        assert_eq!(
            std::fs::read_to_string(offline.local_path.join(name)).unwrap(),
            TRACE
        );
    }
    assert_eq!(hub.requests.lock().unwrap().len(), requests);
}

#[tokio::test]
async fn independent_sibling_files_do_not_overwrite_each_other() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::independent_sibling_files_do_not_overwrite_each_other"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "traces/a.jsonl"},
        {"rfilename": "traces/a.jsonl.aiperf.json"},
        {"rfilename": "traces/b.jsonl"},
        {"rfilename": "traces/b.jsonl.aiperf.json"}
    ]));
    for name in ["a.jsonl", "b.jsonl"] {
        hub.route(
            format!(
                "https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/{name}.aiperf.json"
            ),
            "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}",
        );
    }
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/a.jsonl"),
        TRACE,
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/traces/b.jsonl"),
        "{\"timestamp\":1,\"input_length\":34,\"output_length\":5}\n",
    );
    let hub = Arc::new(hub);
    let online_a = resolve_with_fetcher("hf://org/repo/traces/a.jsonl", None, hub.clone())
        .await
        .unwrap();
    let online_b = resolve_with_fetcher("hf://org/repo/traces/b.jsonl", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(online_a.local_path).unwrap(), TRACE);
    assert!(
        std::fs::read_to_string(online_b.local_path)
            .unwrap()
            .contains("\"input_length\":34")
    );
    let requests = hub.requests.lock().unwrap().len();

    // SAFETY: this test runs in an isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "1") };
    let offline_a = resolve_with_fetcher("hf://org/repo/traces/a.jsonl", None, hub.clone())
        .await
        .unwrap();
    let offline_b = resolve_with_fetcher("hf://org/repo/traces/b.jsonl", None, hub.clone())
        .await
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(offline_a.local_path).unwrap(),
        TRACE
    );
    assert!(
        std::fs::read_to_string(offline_b.local_path)
            .unwrap()
            .contains("\"input_length\":34")
    );
    assert_eq!(hub.requests.lock().unwrap().len(), requests);
}

#[cfg(unix)]
#[tokio::test]
async fn moving_ref_symlinked_metadata_fails_before_fresh_hub_access() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::moving_ref_symlinked_metadata_fails_before_fresh_hub_access"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([{"rfilename": "trace.jsonl"}]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
        TRACE,
    );
    let hub = Arc::new(hub);
    resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap();
    let requests = hub.requests.lock().unwrap().len();

    use sha2::Digest;
    let endpoint_digest = blake3::hash(b"https://hub.test").to_hex().to_string();
    let key = format!("hf-meta-v1:{endpoint_digest}:org/repo:main@{COMMIT}");
    let entry = temporary
        .path()
        .join(format!("{:x}", sha2::Sha256::digest(key.as_bytes())));
    std::fs::remove_dir_all(&entry).unwrap();
    std::os::unix::fs::symlink(temporary.path(), &entry).unwrap();
    let error = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap_err();
    assert_eq!(
        error.kind,
        aiperf_workloads::dataset::remote::RemoteErrorKind::UnsafePath
    );
    assert_eq!(hub.requests.lock().unwrap().len(), requests);
}

#[tokio::test]
async fn case_variant_directory_aliases_fail_before_data_publication() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::case_variant_directory_aliases_fail_before_data_publication"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "aiperf.json"},
        {"rfilename": "traces/A.jsonl"},
        {"rfilename": "traces/a.jsonl"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"path\":\"traces\"}",
    );
    let hub = Arc::new(hub);
    let error = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap_err();
    assert_eq!(
        error.kind,
        aiperf_workloads::dataset::remote::RemoteErrorKind::Incompatible
    );
    assert!(error.what.contains("case-insensitive path aliases"));
    assert_eq!(hub.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn oversized_revision_metadata_fails_before_any_manifest_or_data_request() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::oversized_revision_metadata_fails_before_any_manifest_or_data_request"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.route(
        "https://hub.test/api/datasets/org/repo/revision/main?blobs=true".to_owned(),
        Bytes::from(vec![b' '; 16 * 1024 * 1024 + 1]),
    );
    let hub = Arc::new(hub);
    let error = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, hub.clone())
        .await
        .unwrap_err();
    assert_eq!(
        error.kind,
        aiperf_workloads::dataset::remote::RemoteErrorKind::ManifestInvalid
    );
    assert_eq!(hub.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn oversized_manifest_fails_before_any_data_request_or_cache_publication() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::oversized_manifest_fails_before_any_data_request_or_cache_publication"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "aiperf.json"},
        {"rfilename": "trace.jsonl"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/aiperf.json"),
        Bytes::from(vec![b' '; 1024 * 1024 + 1]),
    );
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.jsonl"),
        TRACE,
    );
    let hub = Arc::new(hub);
    let error = resolve_with_fetcher("hf://org/repo", None, hub.clone())
        .await
        .unwrap_err();
    assert_eq!(
        error.kind,
        aiperf_workloads::dataset::remote::RemoteErrorKind::ManifestInvalid
    );
    assert_eq!(hub.requests.lock().unwrap().len(), 2);
}

struct LoopbackHub {
    base_url: String,
    requests: Arc<Mutex<Vec<String>>>,
}

fn loopback_hub(routes: Vec<(&'static str, Vec<u8>, bool)>) -> LoopbackHub {
    use std::io::{Read as _, Write as _};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let requests = Arc::new(Mutex::new(Vec::new()));
    let captured = requests.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buffer = [0_u8; 4096];
            let read = stream.read(&mut buffer).unwrap_or(0);
            let request = String::from_utf8_lossy(&buffer[..read]);
            let target = request
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .unwrap_or("/");
            captured.lock().unwrap().push(target.to_owned());
            let Some((_, body, chunked)) = routes.iter().find(|(route, _, _)| *route == target)
            else {
                let _ = stream.write_all(
                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                );
                continue;
            };
            if *chunked {
                let _ = stream.write_all(
                    b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n",
                );
                for chunk in body.chunks(16 * 1024) {
                    if stream
                        .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                        .and_then(|_| stream.write_all(chunk))
                        .and_then(|_| stream.write_all(b"\r\n"))
                        .is_err()
                    {
                        break;
                    }
                }
                let _ = stream.write_all(b"0\r\n\r\n");
            } else {
                let headers = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(headers.as_bytes());
                let _ = stream.write_all(body);
            }
            let _ = stream.flush();
        }
    });
    LoopbackHub {
        base_url: format!("http://{address}"),
        requests,
    }
}

fn assert_cache_entry_absent(cache: &std::path::Path, key: &str) {
    use sha2::Digest as _;

    let entry = cache.join(format!("{:x}", sha2::Sha256::digest(key.as_bytes())));
    assert!(
        !entry.exists(),
        "refused response published {}",
        entry.display()
    );
}

fn loopback_fetcher() -> Arc<dyn DatasetFetcher> {
    Arc::new(aiperf_workloads::dataset::fetch::HttpDatasetFetcher::default().with_trust_env(true))
}

#[tokio::test]
async fn loopback_revision_metadata_enforces_declared_and_chunked_16_mib_limits() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::loopback_revision_metadata_enforces_declared_and_chunked_16_mib_limits"
        ),
        &[],
    ) {
        return;
    }
    for chunked in [false, true] {
        let temporary = trusted_tempdir();
        isolate(temporary.path());
        let hub = loopback_hub(vec![(
            "/api/datasets/org/repo/revision/main?blobs=true",
            vec![b' '; 16 * 1024 * 1024 + 1],
            chunked,
        )]);
        // SAFETY: this loop runs in one isolated child process.
        unsafe { std::env::set_var("HF_ENDPOINT", &hub.base_url) };
        let error = resolve_with_fetcher("hf://org/repo/trace.jsonl", None, loopback_fetcher())
            .await
            .unwrap_err();
        assert_eq!(
            error.kind,
            aiperf_workloads::dataset::remote::RemoteErrorKind::ManifestInvalid,
            "chunked={chunked}"
        );
        assert_eq!(hub.requests.lock().unwrap().len(), 1);
        let endpoint_digest = blake3::hash(hub.base_url.as_bytes()).to_hex().to_string();
        assert_cache_entry_absent(
            temporary.path(),
            &format!("hf-meta-v1:{endpoint_digest}:org/repo:main"),
        );
        assert_cache_entry_absent(
            temporary.path(),
            &format!("hf-file-v1:{endpoint_digest}:org/repo:trace.jsonl@{COMMIT}"),
        );
    }
}

#[tokio::test]
async fn loopback_manifest_enforces_declared_and_chunked_1_mib_limits_without_publication() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::loopback_manifest_enforces_declared_and_chunked_1_mib_limits_without_publication"
        ),
        &[],
    ) {
        return;
    }
    for chunked in [false, true] {
        let temporary = trusted_tempdir();
        isolate(temporary.path());
        let metadata = serde_json::json!({
            "sha": COMMIT,
            "siblings": [
                {"rfilename": "aiperf.json"},
                {"rfilename": "trace.jsonl", "size": TRACE.len()}
            ]
        });
        let hub = loopback_hub(vec![
            (
                "/api/datasets/org/repo/revision/main?blobs=true",
                metadata.to_string().into_bytes(),
                false,
            ),
            (
                "/datasets/org/repo/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/aiperf.json",
                vec![b' '; 1024 * 1024 + 1],
                chunked,
            ),
            (
                "/datasets/org/repo/resolve/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa/trace.jsonl",
                TRACE.as_bytes().to_vec(),
                false,
            ),
        ]);
        // SAFETY: this loop runs in one isolated child process.
        unsafe { std::env::set_var("HF_ENDPOINT", &hub.base_url) };
        let error = resolve_with_fetcher("hf://org/repo", None, loopback_fetcher())
            .await
            .unwrap_err();
        assert_eq!(
            error.kind,
            aiperf_workloads::dataset::remote::RemoteErrorKind::ManifestInvalid,
            "chunked={chunked}"
        );
        assert_eq!(hub.requests.lock().unwrap().len(), 2);
        let endpoint_digest = blake3::hash(hub.base_url.as_bytes()).to_hex().to_string();
        assert_cache_entry_absent(
            temporary.path(),
            &format!("hf-file-v1:{endpoint_digest}:org/repo:aiperf.json@{COMMIT}"),
        );
        assert_cache_entry_absent(
            temporary.path(),
            &format!("hf-file-v1:{endpoint_digest}:org/repo:trace.jsonl@{COMMIT}"),
        );
    }
}

#[tokio::test]
async fn dag_jsonl_stop_precedes_hf_data_download() {
    let temporary = trusted_tempdir();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(module_path!(), "::dag_jsonl_stop_precedes_hf_data_download"),
        &[],
    ) {
        return;
    }
    isolate(temporary.path());
    let mut hub = Hub::default();
    hub.metadata(serde_json::json!([
        {"rfilename": "trace.dag.jsonl"},
        {"rfilename": "trace.dag.jsonl.aiperf.json"}
    ]));
    hub.route(
        format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.dag.jsonl.aiperf.json"),
        "{\"aiperf_manifest_version\":1,\"format\":\"dag_jsonl\"}",
    );
    let mut hub = Arc::new(hub);
    let error = resolve_with_fetcher("hf://org/repo/trace.dag.jsonl", None, hub.clone())
        .await
        .expect_err("an unsettled DAG must stop after its sidecar");
    assert!(error.to_string().contains("explicit stop condition"));
    {
        let requests = hub.requests.lock().unwrap();
        assert_eq!(requests.len(), 2, "{requests:?}");
        assert!(!requests.iter().any(|url| url.ends_with("/trace.dag.jsonl")));
    }

    Arc::get_mut(&mut hub)
        .expect("the failed resolve releases its fetcher")
        .route(
            format!("https://hub.test/datasets/org/repo/resolve/{COMMIT}/trace.dag.jsonl"),
            "{\"session_id\":\"r0\"}\n",
        );
    let resolved = resolve_with_fetcher_and_constraints(
        "hf://org/repo/trace.dag.jsonl",
        None,
        hub.clone(),
        ResolveConstraints {
            authored_profiling_stop: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("an authored stop permits the corpus download");
    assert_eq!(resolved.format.as_deref(), Some("dag_jsonl"));
}
