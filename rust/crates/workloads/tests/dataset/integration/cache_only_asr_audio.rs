// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-only acquisition never fetches a remote ASR clip.
//!
//! The `hf_asr` loader downloads a row's remote audio (`src`/`path`/string
//! URL) through the load's fetcher. A remote clip has no verified cache
//! identity, so under [`AcquisitionPolicy::CacheOnly`] the load must fail
//! closed before the fetcher is touched — and fail the whole load rather than
//! skip the row, which would silently benchmark a different corpus.
//!
//! Each test drives the real loader with the real HTTP fetcher against a
//! loopback origin that counts accepted TCP connections. The negative proof
//! covers every remote form a row can carry (`[{"src": url}]`, `{"path": url}`
//! and a plain string URL) in a mixed corpus (embedded, remote, local): it
//! opens **zero** connections, writes nothing to the fetcher's response cache
//! and never echoes the URL's credentials. The same corpora then load under a
//! native policy and do reach the origin, and a reload over the response-cached
//! clips is refused just the same. The positives prove cache-only still serves
//! embedded clips, local files and a pinned cached Hugging Face revision.
//!
//! The tests mutate process-global environment, so each runs in a fresh child
//! process through [`aiperf_test_support::isolation::ran_in_child`], with the
//! environment settled before its runtime exists. The origin, isolation and
//! cache helpers are shared with the URL suite in `support/cache_only_origin.rs`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use aiperf_test_support::env_guard::{EnvVarRestore, env_lock};
use aiperf_workloads::dataset::asr::HfAsrDatasetLoader;
use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::fetch::HttpDatasetFetcher;
use aiperf_workloads::dataset::loader::{
    AcquisitionPolicy, DatasetLoader, DatasetSource, LoadConfig,
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Value, json};

use super::cache_only_origin::{
    COMMIT, CountingOrigin, bind_origin, cache_only, cached_files, isolated, runtime, warm_revision,
};

/// Credentials planted in every remote clip URL; no refusal may echo them.
const SECRETS: [&str; 3] = ["alice", "hunter2", "s3cret"];

/// A deterministic PCM16 mono 16 kHz WAV of `frames` samples.
fn pcm16_wav(frames: usize) -> Vec<u8> {
    let data_len = frames * 2;
    let mut wav = Vec::with_capacity(44 + data_len);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&u32::try_from(36 + data_len).unwrap().to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes()); // PCM
    wav.extend_from_slice(&1_u16.to_le_bytes()); // mono
    wav.extend_from_slice(&16_000_u32.to_le_bytes());
    wav.extend_from_slice(&32_000_u32.to_le_bytes()); // byte rate
    wav.extend_from_slice(&2_u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16_u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&u32::try_from(data_len).unwrap().to_le_bytes());
    for frame in 0..frames {
        let sample = i16::try_from((frame * 37) % 2000).unwrap() - 1000;
        wav.extend_from_slice(&sample.to_le_bytes());
    }
    wav
}

/// An ASR row whose audio is embedded as a WAV data URI.
fn embedded_row() -> Value {
    let uri = format!("data:audio/wav;base64,{}", STANDARD.encode(pcm16_wav(800)));
    json!({"__aiperf_hf_asr": true, "text": "embedded", "audio": {"bytes": uri}})
}

/// An ASR row whose audio is a local WAV file written under `root`.
fn local_row(root: &Path) -> Value {
    let clip = root.join("local.wav");
    std::fs::write(&clip, pcm16_wav(1200)).expect("write the local clip");
    json!({"__aiperf_hf_asr": true, "text": "local", "audio": {"path": clip}})
}

/// Where a row carries its remote clip URL: every form `classify_audio_source`
/// treats as remote.
#[derive(Clone, Copy, Debug)]
enum RemoteForm {
    /// The Dataset Viewer's `[{"src": <url>}]` audio column.
    ViewerSrc,
    /// An audio object whose `path` is a URL.
    ObjectPath,
    /// A JSONL-authored plain string audio value.
    PlainString,
}

impl RemoteForm {
    const ALL: [Self; 3] = [Self::ViewerSrc, Self::ObjectPath, Self::PlainString];

    fn clip(self) -> &'static str {
        match self {
            Self::ViewerSrc => "src.wav",
            Self::ObjectPath => "path.wav",
            Self::PlainString => "plain.wav",
        }
    }
}

/// An ASR row whose audio is a remote clip on `address` in `form`, carrying
/// userinfo and a credential query parameter the refusal must not echo.
fn remote_row(address: std::net::SocketAddr, form: RemoteForm) -> Value {
    let url = format!(
        "http://alice:hunter2@{address}/{}?token=s3cret",
        form.clip()
    );
    let audio = match form {
        RemoteForm::ViewerSrc => json!([{"src": url}]),
        RemoteForm::ObjectPath => json!({"path": url}),
        RemoteForm::PlainString => json!(url),
    };
    json!({"__aiperf_hf_asr": true, "text": "remote", "audio": audio})
}

/// The load failed closed through the cache-only remote-audio guard: a
/// validation error naming the policy and the redacted clip, with no planted
/// credential in the diagnostic.
fn assert_redacted_refusal(context: &str, clip: &str, error: &DatasetError) {
    assert!(
        matches!(error, DatasetError::Validation(_)),
        "{context}: the refusal is a validation error: {error:?}"
    );
    let message = error.to_string();
    assert!(
        message.contains("cache-only acquisition policy")
            && message.contains("remote audio")
            && message.contains("127.0.0.1")
            && message.contains(clip),
        "{context}: the refusal names the policy and the redacted {clip}: {message}"
    );
    for secret in SECRETS {
        assert!(
            !message.contains(secret),
            "{context}: credential {secret:?} leaked into the refusal: {message}"
        );
    }
}

/// Write `rows` as a JSONL corpus and load it with the real loader, the real
/// HTTP fetcher (response cache under `http`) and `acquisition`.
async fn load_corpus(
    root: &Path,
    name: &str,
    rows: &[Value],
    http: &Path,
    acquisition: &AcquisitionPolicy,
) -> Result<usize, DatasetError> {
    let mut jsonl = String::new();
    for row in rows {
        jsonl.push_str(&row.to_string());
        jsonl.push('\n');
    }
    let corpus = root.join(format!("{name}.jsonl"));
    std::fs::write(&corpus, jsonl).expect("write the corpus");
    let mut config = LoadConfig::new(DatasetSource::Path(corpus));
    config.fetcher = Arc::new(HttpDatasetFetcher::new(http));
    config.bearer_token = None;
    config.acquisition = acquisition.clone();
    HfAsrDatasetLoader::default()
        .load(&config)
        .await
        .map(|rows| rows.len())
}

/// A mixed corpus with one remote clip fails the whole cache-only load before
/// any fetch, whichever form carries the URL: zero origin connections, nothing
/// written to the response cache, and a redacted diagnostic. The same corpora
/// load natively and reach the origin once per remote clip, so every form is
/// really remote and the zero is the guard, not an unreachable origin.
#[test]
fn cache_only_asr_refuses_remote_audio_without_reaching_the_origin() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_asr_refuses_remote_audio_without_reaching_the_origin"
    )) {
        return;
    }
    let _lock = env_lock();
    let root = tempfile::tempdir().expect("scratch root");
    let _cache = EnvVarRestore::set("AIPERF_DATASET_CACHE_DIR", root.path().join("dataset"));
    let listener = bind_origin();
    // Declared after the environment guards, so it is dropped before they
    // restore anything.
    let runtime = runtime();
    runtime.block_on(remote_audio_is_refused(root.path(), listener));
}

async fn remote_audio_is_refused(root: &Path, listener: std::net::TcpListener) {
    let origin = CountingOrigin::start(listener, pcm16_wav(1600)).await;
    let http = root.join("http");
    let policy = cache_only(root);
    let local = local_row(root);

    for form in RemoteForm::ALL {
        let rows = [
            embedded_row(),
            remote_row(origin.address(), form),
            local.clone(),
        ];
        let error = load_corpus(root, "mixed", &rows, &http, &policy)
            .await
            .expect_err("a cache-only corpus with a remote clip is refused");
        assert_redacted_refusal(&format!("{form:?}"), form.clip(), &error);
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

    // Under the native policy every form is fetched: one more connection per
    // form, and the clip is retained alongside the embedded and local clips.
    for form in RemoteForm::ALL {
        let before = origin.accepted();
        let rows = [
            embedded_row(),
            remote_row(origin.address(), form),
            local.clone(),
        ];
        let loaded = load_corpus(root, "mixed", &rows, &http, &AcquisitionPolicy::default())
            .await
            .unwrap_or_else(|error| panic!("{form:?}: a native load fetches the clip: {error}"));
        assert_eq!(loaded, 3, "{form:?}: every clip is retained natively");
        assert!(
            origin.accepted() > before,
            "{form:?}: the native load must reach the origin"
        );
    }
    let reached = origin.accepted();
    assert!(
        cached_files(&http) > 0,
        "the native loads leave the clips in the fetcher's response cache"
    );

    // A response-cached clip is still not a verified cache: the same guard
    // refuses it, still without echoing a credential, and opens no connection.
    let rows: Vec<Value> = RemoteForm::ALL
        .into_iter()
        .map(|form| remote_row(origin.address(), form))
        .collect();
    let error = load_corpus(root, "cached", &rows, &http, &policy)
        .await
        .expect_err("a response-cached remote clip is still refused under cache-only");
    assert_redacted_refusal("cached reload", RemoteForm::ALL[0].clip(), &error);
    assert_eq!(
        origin.finish().await,
        reached,
        "the cache-only reload opened a connection to the origin"
    );
}

/// Cache-only acquisition still serves every clip it can prove local: embedded
/// and local-file clips from a JSONL corpus, and embedded clips from a pinned
/// cached Hugging Face revision — with the Hub API endpoint pointed at a
/// counting origin that accepts zero connections.
#[test]
fn cache_only_asr_still_loads_embedded_local_and_pinned_cached_audio() {
    if isolated(concat!(
        module_path!(),
        "::cache_only_asr_still_loads_embedded_local_and_pinned_cached_audio"
    )) {
        return;
    }
    let _lock = env_lock();
    let root = tempfile::tempdir().expect("scratch root");
    let _cache = EnvVarRestore::set("AIPERF_DATASET_CACHE_DIR", root.path().join("dataset"));
    let listener = bind_origin();
    let address = listener.local_addr().expect("origin address");
    // Hub API and resolve requests are resolved through `HF_ENDPOINT`, so they
    // would land on the counting origin. Cache-only acquisition never selects
    // the Dataset Viewer route (`resolve_hf_acquisition_route`).
    let _endpoint = EnvVarRestore::set("HF_ENDPOINT", format!("http://{address}"));
    let runtime = runtime();
    runtime.block_on(local_and_cached_audio_load(root.path(), listener));
}

async fn local_and_cached_audio_load(root: &Path, listener: std::net::TcpListener) {
    let origin = CountingOrigin::start(listener, pcm16_wav(1600)).await;
    let http: PathBuf = root.join("http");
    let policy = cache_only(root);

    let loaded = load_corpus(
        root,
        "local",
        &[embedded_row(), local_row(root)],
        &http,
        &policy,
    )
    .await
    .expect("embedded and local clips load under cache-only");
    assert_eq!(loaded, 2);

    let fetcher = Arc::new(HttpDatasetFetcher::new(&http));
    let mut shard = String::new();
    for _ in 0..2 {
        shard.push_str(&embedded_row().to_string());
        shard.push('\n');
    }
    warm_revision(
        policy.hf_endpoint(),
        &root.join("hub"),
        &fetcher,
        "org/speech",
        shard.as_bytes(),
    );
    let mut config = LoadConfig::new(DatasetSource::HuggingFace {
        dataset: "org/speech".into(),
        config: "default".into(),
        split: "train".into(),
        revision: Some(COMMIT.into()),
        max_rows: None,
    });
    config.fetcher = fetcher;
    config.bearer_token = None;
    config.acquisition = policy;
    let rows = HfAsrDatasetLoader::default()
        .load(&config)
        .await
        .expect("a pinned cached revision with embedded clips loads under cache-only");
    assert_eq!(rows.len(), 2);

    assert_eq!(
        origin.finish().await,
        0,
        "cache-only ASR acquisition of local and cached clips reached the origin"
    );
}
