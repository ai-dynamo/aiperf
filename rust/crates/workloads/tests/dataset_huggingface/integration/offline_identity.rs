// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-only acquisition proves revision, coordinate and complete shard identity.

use crate::dataset_huggingface_integration::hf_cache::with_hf_env;
use aiperf_workloads::dataset::huggingface::{
    cached_revision_files, hf_hub_cache_path_for_endpoint, revision_cache_key,
};
use aiperf_workloads::dataset::{fetch::HttpDatasetFetcher, loader::DatasetSource};
use aiperf_workloads::hosted::preparation::acquisition_policy;
use serde_json::json;

const COMMIT: &str = "0123456789abcdef0123456789abcdef01234567";
const PUBLIC_ENDPOINT: &str = "https://huggingface.co";

fn source(revision: Option<&str>, split: &str) -> DatasetSource {
    DatasetSource::HuggingFace {
        dataset: "org/corpus".into(),
        config: "default".into(),
        split: split.into(),
        revision: revision.map(str::to_owned),
        max_rows: None,
    }
}

#[test]
fn offline_identity_requires_metadata_and_every_selected_shard() {
    let hub = tempfile::tempdir().unwrap();
    let http = tempfile::tempdir().unwrap();
    let fetcher = HttpDatasetFetcher::new(http.path());
    let repo = hub.path().join("datasets--org--corpus");
    let snapshot = repo.join("snapshots").join(COMMIT);
    std::fs::create_dir_all(&snapshot).unwrap();
    let identity = source(Some(COMMIT), "train");
    let error = cached_revision_files(PUBLIC_ENDPOINT, hub.path(), &fetcher, &identity)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains(COMMIT) && error.contains("metadata"),
        "{error}"
    );

    let metadata = json!({"sha": COMMIT, "siblings": [
        {"rfilename": "train-0.jsonl", "size": 3},
        {"rfilename": "train-1.jsonl", "size": 3}
    ]});
    fetcher
        .seed_cache_entry(
            &revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", COMMIT).unwrap(),
            metadata.to_string().as_bytes(),
        )
        .unwrap();
    std::fs::write(snapshot.join("train-0.jsonl"), b"{}\n").unwrap();
    let error = cached_revision_files(PUBLIC_ENDPOINT, hub.path(), &fetcher, &identity)
        .unwrap_err()
        .to_string();
    assert!(error.contains("train-1.jsonl"), "{error}");
    std::fs::write(snapshot.join("train-1.jsonl"), b"{").unwrap();
    let error = cached_revision_files(PUBLIC_ENDPOINT, hub.path(), &fetcher, &identity)
        .unwrap_err()
        .to_string();
    assert!(error.contains("incomplete"), "{error}");
    std::fs::write(snapshot.join("train-1.jsonl"), b"{}\n").unwrap();
    let cached = cached_revision_files(PUBLIC_ENDPOINT, hub.path(), &fetcher, &identity).unwrap();
    assert_eq!(cached.commit, COMMIT);
    assert_eq!(cached.shards.len(), 2);
    // The repository path is retained beside the cached blob: it, not the
    // blob name, selects the shard's reader.
    assert_eq!(cached.shards[0].path, "train-0.jsonl");
    assert_eq!(cached.shards[1].path, "train-1.jsonl");
    assert_eq!(std::fs::read(&cached.shards[0].local).unwrap(), b"{}\n");

    // Same cache, different revision or split: neither is the acquired identity.
    assert!(
        cached_revision_files(
            PUBLIC_ENDPOINT,
            hub.path(),
            &fetcher,
            &source(Some("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"), "train")
        )
        .is_err()
    );
    assert!(
        cached_revision_files(
            PUBLIC_ENDPOINT,
            hub.path(),
            &fetcher,
            &source(Some(COMMIT), "test")
        )
        .is_err()
    );
    assert!(
        cached_revision_files(
            PUBLIC_ENDPOINT,
            hub.path(),
            &fetcher,
            &source(None, "train")
        )
        .is_err()
    );
    // A named online acquisition does not write immutable revision metadata:
    // revision_cache_key returns None for "main". Model that actual output,
    // rather than reusing the explicitly commit-pinned metadata planted above.
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    assert_eq!(
        revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", "main"),
        None
    );
    let named_http = tempfile::tempdir().unwrap();
    let named_fetcher = HttpDatasetFetcher::new(named_http.path());
    let miss = cached_revision_files(
        PUBLIC_ENDPOINT,
        hub.path(),
        &named_fetcher,
        &source(Some("main"), "train"),
    )
    .unwrap_err()
    .to_string();
    assert!(miss.contains("metadata"), "{miss}");
}

/// A native mirror cache warmed at an immutable revision remains consumable
/// through hosted offline preparation's automatically selected dataset root.
#[test]
fn hosted_offline_policy_reads_the_endpoint_scoped_dataset_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hosted_offline_policy_reads_the_endpoint_scoped_dataset_cache"
        ),
        &[],
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let http = tempfile::tempdir().unwrap();
    let mirror = "http://127.0.0.1:9";
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let scoped = hf_hub_cache_path_for_endpoint(&home.path().join("hub"), mirror);
        let snapshot = scoped
            .join("datasets--org--corpus")
            .join("snapshots")
            .join(COMMIT);
        std::fs::create_dir_all(&snapshot).unwrap();
        let body = b"{}\n";
        std::fs::write(snapshot.join("train-0.jsonl"), body).unwrap();
        let fetcher = HttpDatasetFetcher::new(http.path());
        fetcher
            .seed_cache_entry(
                &revision_cache_key(mirror, "org/corpus", COMMIT).unwrap(),
                json!({"sha": COMMIT, "siblings": [
                    {"rfilename": "train-0.jsonl", "size": body.len()}
                ]})
                .to_string()
                .as_bytes(),
            )
            .unwrap();

        let hosted_env = {
            let mut value = aiperf_workloads::hosted::HostEnvironment::default();
            value.hf_endpoint = mirror.to_owned();
            value
        };
        let root = match acquisition_policy(&hosted_env) {
            aiperf_workloads::dataset::loader::AcquisitionPolicy::CacheOnly {
                hf_hub_cache: Some(root),
                ..
            } => root,
            other => panic!("expected the default cache-only policy, got {other:?}"),
        };
        assert_eq!(root, scoped);
        assert_eq!(
            aiperf_core::tokenizers::hugging_face_hub_cache(),
            Some(home.path().join("hub")),
            "tokenizer discovery keeps the unscoped Hub root"
        );
        let cached = cached_revision_files(mirror, &root, &fetcher, &source(Some(COMMIT), "train"))
            .expect("the hosted default finds the warmed mirror revision");
        assert_eq!(cached.commit, COMMIT);
        assert_eq!(cached.shards.len(), 1);
        assert_eq!(std::fs::read(&cached.shards[0].local).unwrap(), body);

        // An authored cache root is already final; endpoint scoping applies
        // only to the automatically selected default.
        let explicit = tempfile::tempdir().unwrap();
        let explicit_policy = acquisition_policy(&{
            let mut value = aiperf_workloads::hosted::HostEnvironment::default();
            value.cache_dir = Some(explicit.path().to_path_buf());
            value.hf_endpoint = mirror.to_owned();
            value
        });
        match explicit_policy {
            aiperf_workloads::dataset::loader::AcquisitionPolicy::CacheOnly {
                hf_hub_cache: Some(root),
                ..
            } => assert_eq!(root, explicit.path()),
            other => panic!("expected an explicit cache-only root, got {other:?}"),
        }
    });
}

#[test]
fn offline_identity_rejects_forged_metadata_and_unsafe_revision_paths() {
    let hub = tempfile::tempdir().unwrap();
    let http = tempfile::tempdir().unwrap();
    let fetcher = HttpDatasetFetcher::new(http.path());
    let key = revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", COMMIT).unwrap();
    fetcher
        .seed_cache_entry(
            &key,
            json!({"sha": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "siblings": []})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
    assert!(
        cached_revision_files(
            PUBLIC_ENDPOINT,
            hub.path(),
            &fetcher,
            &source(Some(COMMIT), "train")
        )
        .is_err()
    );
    for revision in ["../escape", "/absolute", "C:\\escape", "refs/../escape"] {
        let error = cached_revision_files(
            PUBLIC_ENDPOINT,
            hub.path(),
            &fetcher,
            &source(Some(revision), "train"),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("revision identity"), "{error}");
    }
    // Even valid metadata bytes cease to be a hit after same-length corruption.
    fetcher.seed_cache_entry(&key, b"abc").unwrap();
    std::fs::write(fetcher.probe_cache_path(&key), b"xyz").unwrap();
    assert!(
        fetcher
            .cached_bytes_by_key(&key, 16 * 1024 * 1024)
            .is_none()
    );
    assert!(fetcher.cached_bytes_by_key(&key, 2).is_none());
}

/// A recording fetcher that refuses every transport and serves only the
/// verified metadata cache of the wrapped HTTP fetcher.
#[cfg(unix)]
struct CacheOnlyRecorder {
    cache: HttpDatasetFetcher,
    requests: std::sync::Mutex<Vec<String>>,
}

#[cfg(unix)]
#[async_trait::async_trait]
impl aiperf_workloads::dataset::fetch::DatasetFetcher for CacheOnlyRecorder {
    async fn fetch(
        &self,
        url: &str,
        _cache_key: &str,
        _bearer_token: Option<&str>,
    ) -> aiperf_workloads::dataset::error::Result<bytes::Bytes> {
        self.requests.lock().unwrap().push(url.to_owned());
        Err(aiperf_workloads::dataset::error::DatasetError::Validation(
            format!("network fetch of {url}"),
        ))
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _max_response_body_bytes: Option<u64>,
    ) -> aiperf_workloads::dataset::error::Result<bytes::Bytes> {
        self.fetch(url, "", bearer_token).await
    }

    fn cached_entry(&self, cache_key: &str, limit: u64) -> Option<bytes::Bytes> {
        self.cache.cached_bytes_by_key(cache_key, limit)
    }
}

#[cfg(unix)]
#[test]
fn cache_only_load_reads_extensionless_blobs_by_their_shard_names() {
    use aiperf_workloads::dataset::loader::{AcquisitionPolicy, LoadConfig};

    let hub = tempfile::tempdir().unwrap();
    let http = tempfile::tempdir().unwrap();
    let recorder = std::sync::Arc::new(CacheOnlyRecorder {
        cache: HttpDatasetFetcher::new(http.path()),
        requests: Default::default(),
    });
    let repo = hub.path().join("datasets--org--corpus");
    let body = b"{\"text\": \"a\"}\n{\"text\": \"b\"}\n";
    let blob = repo.join("blobs/0f1e2d3c");
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, body).unwrap();
    let shard = repo.join("snapshots").join(COMMIT).join("data/train.jsonl");
    std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink(&blob, &shard).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), COMMIT).unwrap();
    recorder
        .cache
        .seed_cache_entry(
            &revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", COMMIT).unwrap(),
            json!({"sha": COMMIT, "siblings": [
                {"rfilename": "data/train.jsonl", "size": body.len()}
            ]})
            .to_string()
            .as_bytes(),
        )
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let load = |revision: Option<&str>, hf_hub_cache: Option<std::path::PathBuf>| {
        let mut config = LoadConfig::new(source(revision, "train"));
        config.fetcher = recorder.clone();
        config.acquisition = AcquisitionPolicy::CacheOnly {
            hf_endpoint: PUBLIC_ENDPOINT.to_owned(),
            hf_hub_cache,
            remote_cache_dir: None,
        };
        runtime.block_on(aiperf_workloads::dataset::huggingface::load_public_rows(
            &config,
        ))
    };
    for revision in [COMMIT, "main"] {
        let rows = load(Some(revision), Some(hub.path().to_path_buf())).unwrap();
        let texts: Vec<_> = rows.iter().map(|row| row.value["text"].clone()).collect();
        assert_eq!(texts, [json!("a"), json!("b")], "revision {revision}");
    }
    // Unpinned (Viewer) and hub-less cache-only loads fail closed.
    let error = load(None, Some(hub.path().to_path_buf()))
        .unwrap_err()
        .to_string();
    assert!(error.contains("no pinned revision"), "{error}");
    let error = load(Some(COMMIT), None).unwrap_err().to_string();
    assert!(
        error.contains("no resolvable Hugging Face cache"),
        "{error}"
    );
    assert!(
        recorder.requests.lock().unwrap().is_empty(),
        "cache-only acquisition issued requests: {:?}",
        recorder.requests.lock().unwrap()
    );
}

#[cfg(unix)]
#[test]
fn cache_only_whole_document_loads_use_shard_extensions_and_honor_row_caps() {
    use aiperf_workloads::dataset::loader::{AcquisitionPolicy, LoadConfig};
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    for (extension, body) in [
        ("json", br#"[{"text":"a"},{"text":"b"}]"#.as_slice()),
        ("csv", b"text\na\nb\n".as_slice()),
    ] {
        let hub = tempfile::tempdir().unwrap();
        let http = tempfile::tempdir().unwrap();
        let recorder = std::sync::Arc::new(CacheOnlyRecorder {
            cache: HttpDatasetFetcher::new(http.path()),
            requests: Default::default(),
        });
        let repo = hub.path().join("datasets--org--corpus");
        let blob = repo.join("blobs/0f1e2d3c");
        std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::fs::write(&blob, body).unwrap();
        let shard_name = format!("data/train.{extension}");
        let shard = repo.join("snapshots").join(COMMIT).join(&shard_name);
        std::fs::create_dir_all(shard.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(&blob, &shard).unwrap();
        recorder
            .cache
            .seed_cache_entry(
                &revision_cache_key(PUBLIC_ENDPOINT, "org/corpus", COMMIT).unwrap(),
                json!({"sha": COMMIT, "siblings": [{"rfilename": shard_name, "size": body.len()}]})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        let mut config = LoadConfig::new(DatasetSource::HuggingFace {
            dataset: "org/corpus".into(),
            config: "default".into(),
            split: "train".into(),
            revision: Some(COMMIT.into()),
            max_rows: Some(1),
        });
        config.fetcher = recorder.clone();
        config.acquisition = AcquisitionPolicy::CacheOnly {
            hf_endpoint: PUBLIC_ENDPOINT.to_owned(),
            hf_hub_cache: Some(hub.path().into()),
            remote_cache_dir: None,
        };
        let rows = runtime
            .block_on(aiperf_workloads::dataset::huggingface::load_public_rows(
                &config,
            ))
            .unwrap();
        assert_eq!(rows.len(), 1, "{extension}");
        assert_eq!(rows[0].value["text"], "a", "{extension}");
        assert!(recorder.requests.lock().unwrap().is_empty());
    }
}
