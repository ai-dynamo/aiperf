// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Hub branch revalidation, cache reuse, and timeout proofs.

use crate::dataset_huggingface_integration::hf_cache::{
    HF_ENV_VARS, NEW_COMMIT, OLD_COMMIT, warm_branch_cache_at_endpoint, with_hf_env,
};
use aiperf_test_support::env_guard::EnvVarRestore;
use aiperf_workloads::dataset::huggingface::download_dataset_file;

/// A minimal Hub stub for the online revalidation path: answers the
/// repo-info resolution, the metadata probe, and the download, and
/// records every request line so the test can prove which calls happened.
struct StubHub {
    endpoint: String,
    requests: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
    shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl StubHub {
    /// Serve `commit` as the branch head with the given repo-info
    /// siblings; `body` is what downloads of the one file return.
    fn serving(commit: &str, siblings: Vec<serde_json::Value>, body: &'static [u8]) -> Self {
        let info_body = serde_json::json!({"sha": commit, "siblings": siblings})
            .to_string()
            .into_bytes();
        Self::spawn(Some((commit.to_owned(), info_body)), body, true)
    }

    /// Serve the repo-info and metadata probe, but fail the repair download
    /// with a 500 so a test can observe what the repair did before it tried to
    /// fetch replacement bytes.
    ///
    /// Only the `#[cfg(unix)]` symlink-escape test uses this, so it is gated to
    /// match; an ungated helper referenced only from a unix-only call site is
    /// dead code on Windows and fails the warnings-denied build there.
    #[cfg(unix)]
    fn serving_with_failed_download(commit: &str, siblings: Vec<serde_json::Value>) -> Self {
        let info_body = serde_json::json!({"sha": commit, "siblings": siblings})
            .to_string()
            .into_bytes();
        Self::spawn(Some((commit.to_owned(), info_body)), b"", false)
    }

    /// Accept connections and never answer them (a firewalled/half-open
    /// Hub): the revalidation must time out instead of hanging.
    fn stalled() -> Self {
        Self::spawn(None, b"", true)
    }

    fn spawn(head: Option<(String, Vec<u8>)>, body: &'static [u8], download_ok: bool) -> Self {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let requests = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let thread_requests = std::sync::Arc::clone(&requests);
        let thread_shutdown = std::sync::Arc::clone(&shutdown);
        let join = std::thread::spawn(move || {
            use std::io::{BufRead, Write};
            while !thread_shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        if thread_shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        let Some((ref commit, ref info_body)) = head else {
                            // Stall mode: hold the connection open without
                            // answering until shutdown.
                            while !thread_shutdown.load(std::sync::atomic::Ordering::Relaxed) {
                                std::thread::park();
                            }
                            continue;
                        };
                        let mut reader = std::io::BufReader::new(stream.try_clone().unwrap());
                        let mut request_line = String::new();
                        if reader.read_line(&mut request_line).is_err() {
                            continue;
                        }
                        let mut range = String::new();
                        let mut authorization = String::new();
                        loop {
                            let mut line = String::new();
                            match reader.read_line(&mut line) {
                                Ok(0) => break,
                                Ok(_) => {
                                    if line.trim().is_empty() {
                                        break;
                                    }
                                    if let Some(value) = line
                                        .strip_prefix("Range:")
                                        .or_else(|| line.strip_prefix("range:"))
                                    {
                                        range = value.trim().to_owned();
                                    }
                                    if let Some(value) = line
                                        .strip_prefix("Authorization:")
                                        .or_else(|| line.strip_prefix("authorization:"))
                                    {
                                        authorization = value.trim().to_owned();
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        let path = request_line.split_whitespace().nth(1).unwrap_or("");
                        let mut recorded = if range.is_empty() {
                            request_line.trim().to_owned()
                        } else {
                            format!("{} [range={range}]", request_line.trim())
                        };
                        if !authorization.is_empty() {
                            recorded.push_str(&format!(" [authorization={authorization}]"));
                        }
                        thread_requests.lock().unwrap().push(recorded);
                        let (status, headers, payload): (&str, Vec<(&str, String)>, &[u8]) =
                            if path.starts_with("/api/datasets/") {
                                (
                                    "200 OK",
                                    vec![("Content-Type", "application/json".to_owned())],
                                    info_body.as_slice(),
                                )
                            } else if path.contains("/resolve/") && range == "bytes=0-0" {
                                (
                                    "206 Partial Content",
                                    vec![
                                        ("etag", "\"stub-etag\"".to_owned()),
                                        ("x-repo-commit", commit.clone()),
                                        ("Content-Range", format!("bytes 0-0/{}", body.len())),
                                    ],
                                    &[],
                                )
                            } else if path.contains("/resolve/") && download_ok {
                                ("200 OK", vec![], body)
                            } else if path.contains("/resolve/") {
                                ("500 Internal Server Error", vec![], &[])
                            } else {
                                ("404 Not Found", vec![], &[])
                            };
                        let mut response = format!(
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n",
                            payload.len()
                        );
                        for (name, value) in headers {
                            response.push_str(&format!("{name}: {value}\r\n"));
                        }
                        response.push_str("\r\n");
                        let mut stream = reader.into_inner();
                        if stream.write_all(response.as_bytes()).is_ok() {
                            let _ = stream.write_all(payload);
                        }
                        let _ = stream.flush();
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            endpoint: format!("http://127.0.0.1:{port}"),
            requests,
            shutdown,
            join: Some(join),
        }
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }
}

impl Drop for StubHub {
    fn drop(&mut self) {
        self.shutdown
            .store(true, std::sync::atomic::Ordering::Relaxed);
        // Wake either a parked stalled connection or the blocking accept loop.
        if let Some(join) = &self.join {
            join.thread().unpark();
        }
        let _ = std::net::TcpStream::connect(self.endpoint.strip_prefix("http://").unwrap());
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

#[test]
fn moving_revision_revalidates_against_the_hub() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::moving_revision_revalidates_against_the_hub"
        ),
        &[],
    ) {
        return;
    }
    // Python parity: a cached branch revision is HEAD-checked on every
    // download and re-fetched when the branch moved; a fresh cache serves
    // without a download (huggingface_hub `hf_hub_download`).
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    let stub = StubHub::serving(
        NEW_COMMIT,
        vec![
            serde_json::json!({"rfilename": "data.jsonl", "blobId": "etag-not-in-the-local-cache"}),
        ],
        b"fresh\n",
    );
    warm_branch_cache_at_endpoint(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "data.jsonl",
        b"stale\n",
    );
    let endpoint = stub.endpoint.clone();
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let path = download_dataset_file(&endpoint, dataset, "main", "data.jsonl")
            .expect("moved branch re-downloads");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            b"fresh\n",
            "the moved branch serves the new snapshot"
        );
        let refs = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
            &home.path().join("hub"),
            &endpoint,
        )
        .join("datasets--acme--widgets/refs/main");
        assert_eq!(
            std::fs::read_to_string(refs).unwrap(),
            NEW_COMMIT,
            "the download rewrites the ref to the new head"
        );

        let first_round = stub.requests();
        assert!(
            first_round
                .iter()
                .any(|line| line.contains("/api/datasets/acme/widgets/revision/main")),
            "the branch was resolved against the Hub: {first_round:?}"
        );
        let downloads = first_round
            .iter()
            .filter(|line| line.contains("/resolve/"))
            .count();

        // A second call with a fresh cache: the revalidation request
        // still happens (that is the HEAD-check parity), but no new
        // download does.
        let path = download_dataset_file(&endpoint, dataset, "main", "data.jsonl")
            .expect("fresh cache serves");
        assert_eq!(std::fs::read(&path).unwrap(), b"fresh\n");
        let second_round = stub.requests();
        assert_eq!(
            second_round
                .iter()
                .filter(|line| line.contains("/resolve/"))
                .count(),
            downloads,
            "a fresh cache must not re-download: {second_round:?}"
        );
        assert!(
            second_round
                .iter()
                .filter(|line| line.contains("/api/datasets/"))
                .count()
                > first_round
                    .iter()
                    .filter(|line| line.contains("/api/datasets/"))
                    .count(),
            "the second call still revalidates: {second_round:?}"
        );
    });
}

/// Every supported automatic cache root selects the same writer and hosted
/// reader location, for both the public Hub and an authority-scoped mirror.
#[test]
fn automatic_cache_roots_match_online_writer_and_hosted_offline_reader() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::automatic_cache_roots_match_online_writer_and_hosted_offline_reader"
        ),
        &[],
    ) {
        return;
    }
    let root = tempfile::tempdir().unwrap();
    let cases = [
        (
            "HF_HOME",
            root.path().join("hf-home"),
            root.path().join("hf-home/hub"),
        ),
        (
            "HF_HUB_CACHE",
            root.path().join("hub-cache"),
            root.path().join("hub-cache"),
        ),
        (
            "HUGGINGFACE_HUB_CACHE",
            root.path().join("huggingface-hub-cache"),
            root.path().join("huggingface-hub-cache"),
        ),
        (
            "XDG_CACHE_HOME",
            root.path().join("xdg"),
            root.path().join("xdg/huggingface/hub"),
        ),
        (
            "HOME",
            root.path().join("home"),
            root.path().join("home/.cache/huggingface/hub"),
        ),
    ];
    let dataset = "acme/widgets";
    let body = b"fresh\n";
    for (variable, value, base) in cases {
        let stub = StubHub::serving(
            NEW_COMMIT,
            vec![serde_json::json!({"rfilename": "data.jsonl", "size": body.len()})],
            body,
        );
        let mirror = stub.endpoint.clone();
        with_hf_env(&[(variable, value.to_str().unwrap())], || {
            let public_root = aiperf_workloads::dataset::huggingface::automatic_hf_hub_cache_path(
                "https://huggingface.co",
            )
            .unwrap();
            assert_eq!(public_root, base, "public Hub root under {variable}");
            let scoped =
                aiperf_workloads::dataset::huggingface::automatic_hf_hub_cache_path(&mirror)
                    .unwrap();
            assert_eq!(
                scoped,
                aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
                    &base, &mirror,
                ),
                "mirror root under {variable}"
            );

            let local = download_dataset_file(&mirror, dataset, NEW_COMMIT, "data.jsonl")
                .expect("the immutable mirror download succeeds");
            assert!(local.starts_with(&scoped), "writer root under {variable}");
            assert_eq!(std::fs::read(&local).unwrap(), body);

            // Warm the unscoped public-Hub layout directly; no test performs a
            // real public-Hub network request.
            let public_snapshot = public_root
                .join("datasets--acme--widgets/snapshots")
                .join(NEW_COMMIT);
            std::fs::create_dir_all(&public_snapshot).unwrap();
            std::fs::write(public_snapshot.join("data.jsonl"), body).unwrap();

            let http = tempfile::tempdir().unwrap();
            let fetcher = aiperf_workloads::dataset::fetch::HttpDatasetFetcher::new(http.path());
            for endpoint in ["https://huggingface.co", mirror.as_str()] {
                fetcher
                    .seed_cache_entry(
                        &aiperf_workloads::dataset::huggingface::revision_cache_key(
                            endpoint, dataset, NEW_COMMIT,
                        )
                        .unwrap(),
                        serde_json::json!({"sha": NEW_COMMIT, "siblings": [
                            {"rfilename": "data.jsonl", "size": body.len()}
                        ]})
                        .to_string()
                        .as_bytes(),
                    )
                    .unwrap();
                let expected_root = if endpoint == "https://huggingface.co" {
                    &public_root
                } else {
                    &scoped
                };
                let mut hosted_env = aiperf_workloads::hosted::HostEnvironment::default();
                hosted_env.hf_endpoint = endpoint.to_owned();
                let policy = aiperf_workloads::hosted::preparation::acquisition_policy(&hosted_env);
                let (reader_root, reader_endpoint) = match policy {
                    aiperf_workloads::dataset::loader::AcquisitionPolicy::CacheOnly {
                        hf_endpoint,
                        hf_hub_cache: Some(root),
                        ..
                    } => (root, hf_endpoint),
                    other => panic!("expected the default cache-only policy, got {other:?}"),
                };
                assert_eq!(&reader_root, expected_root, "reader root under {variable}");
                assert_eq!(reader_endpoint, endpoint);
                let cached = aiperf_workloads::dataset::huggingface::cached_revision_files(
                    endpoint,
                    &reader_root,
                    &fetcher,
                    &aiperf_workloads::dataset::loader::DatasetSource::HuggingFace {
                        dataset: dataset.to_owned(),
                        config: "default".to_owned(),
                        split: "data".to_owned(),
                        max_rows: None,
                        revision: Some(NEW_COMMIT.to_owned()),
                    },
                )
                .expect("the hosted offline resolver reads the warmed cache");
                assert_eq!(cached.commit, NEW_COMMIT);
                assert_eq!(cached.shards.len(), 1);
                assert_eq!(std::fs::read(&cached.shards[0].local).unwrap(), body);
            }
        });
    }
}

/// The concrete dataset client downloads through the loopback Hub for every
/// false spelling, and restores each override before the next case. A padded
/// true value is the positive offline cache-hit control.
#[test]
fn false_offline_values_download_through_the_real_hub() {
    let cleared = HF_ENV_VARS
        .iter()
        .map(|variable| (*variable, None))
        .collect::<Vec<_>>();
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::false_offline_values_download_through_the_real_hub"
        ),
        &cleared,
    ) {
        return;
    }
    let dataset = "acme/widgets";
    let stub = StubHub::serving(
        NEW_COMMIT,
        vec![serde_json::json!({"rfilename": "data.jsonl"})],
        b"fresh\n",
    );
    let endpoint = stub.endpoint.clone();
    for (variable, value) in [
        ("HF_HUB_OFFLINE", "0"),
        ("HF_HUB_OFFLINE", "false"),
        ("HF_HUB_OFFLINE", "off"),
        ("HF_HUB_OFFLINE", "unrelated"),
        ("TRANSFORMERS_OFFLINE", " false "),
        ("TRANSFORMERS_OFFLINE", ""),
        ("TRANSFORMERS_OFFLINE", "no"),
        ("TRANSFORMERS_OFFLINE", " \t\n "),
    ] {
        let home = tempfile::tempdir().expect("cold HF home per false value");
        let _home = EnvVarRestore::set("HF_HOME", home.path());
        let _endpoint = EnvVarRestore::set("HF_ENDPOINT", endpoint.as_str());
        let before = stub.requests().len();
        {
            let _offline = EnvVarRestore::set(variable, value);
            let path = download_dataset_file(endpoint.as_str(), dataset, NEW_COMMIT, "data.jsonl")
                .expect("false offline values download through the real dataset client");
            assert_eq!(std::fs::read(&path).unwrap(), b"fresh\n");
        }
        assert_eq!(std::env::var_os(variable), None, "{variable} was restored");
        let requests = stub.requests();
        assert!(
            requests.len() > before,
            "{variable}={value:?} reached the Hub"
        );
        assert!(
            requests[before..]
                .iter()
                .any(|line| line.contains("/resolve/")),
            "{variable}={value:?} downloaded the shard: {requests:?}"
        );
    }

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt as _;

        let home = tempfile::tempdir().expect("non-Unicode cold HF home");
        let _home = EnvVarRestore::set("HF_HOME", home.path());
        let _endpoint = EnvVarRestore::set("HF_ENDPOINT", endpoint.as_str());
        let before = stub.requests().len();
        {
            let _offline = EnvVarRestore::set(
                "TRANSFORMERS_OFFLINE",
                std::ffi::OsString::from_vec(vec![0xff]),
            );
            let path = download_dataset_file(endpoint.as_str(), dataset, NEW_COMMIT, "data.jsonl")
                .expect("non-Unicode keeps the real dataset client online");
            assert_eq!(std::fs::read(&path).unwrap(), b"fresh\n");
        }
        assert_eq!(std::env::var_os("TRANSFORMERS_OFFLINE"), None);
        let requests = stub.requests();
        assert!(
            requests[before..]
                .iter()
                .any(|line| line.contains("/resolve/")),
            "non-Unicode downloaded the shard: {requests:?}"
        );
    }

    let home = tempfile::tempdir().expect("warm HF home for padded true");
    warm_branch_cache_at_endpoint(
        home.path(),
        endpoint.as_str(),
        dataset,
        "main",
        NEW_COMMIT,
        "data.jsonl",
        b"cached\n",
    );
    let _home = EnvVarRestore::set("HF_HOME", home.path());
    let _endpoint = EnvVarRestore::set("HF_ENDPOINT", endpoint.as_str());
    let before = stub.requests().len();
    {
        let _offline = EnvVarRestore::set("TRANSFORMERS_OFFLINE", " true ");
        let path = download_dataset_file(endpoint.as_str(), dataset, "main", "data.jsonl")
            .expect("padded true serves the cache offline");
        assert_eq!(std::fs::read(&path).unwrap(), b"cached\n");
    }
    assert_eq!(std::env::var_os("TRANSFORMERS_OFFLINE"), None);
    assert_eq!(
        stub.requests().len(),
        before,
        "offline cache hit avoids the Hub"
    );
}

/// The real cache layout: the snapshot entry links to `blobs/<etag>` and
/// `refs/<branch>` names the commit.
// A cache fixture is entirely positional: every parameter is one dimension of
// the `hf-hub` on-disk layout this helper reproduces, and a one-use argument
// struct would only move those names to the call sites.
#[allow(clippy::too_many_arguments)]
fn warm_branch_cache_with_blob(
    home: &std::path::Path,
    endpoint: &str,
    dataset: &str,
    branch: &str,
    commit: &str,
    path: &str,
    etag: &str,
    body: &[u8],
) {
    let repo_dir = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.join("hub"),
        endpoint,
    )
    .join(format!("datasets--{}", dataset.replace('/', "--")));
    let blob = repo_dir.join("blobs").join(etag);
    std::fs::create_dir_all(blob.parent().unwrap()).unwrap();
    std::fs::write(&blob, body).unwrap();
    let snapshot_file = repo_dir.join("snapshots").join(commit).join(path);
    std::fs::create_dir_all(snapshot_file.parent().unwrap()).unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&blob, &snapshot_file).unwrap();
    #[cfg(not(unix))]
    std::fs::copy(&blob, &snapshot_file).unwrap();
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs").join(branch), commit).unwrap();
}

#[test]
fn moved_branch_with_unchanged_content_relinks_without_downloading() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::moved_branch_with_unchanged_content_relinks_without_downloading"
        ),
        &[],
    ) {
        return;
    }
    // huggingface_hub parity: a branch move whose
    // etag is unchanged reuses the cached blob — no download at all.
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    // The etag is the content's digest, as the Hub reports it: the cache
    // verifies a relinked blob against it when no Hub size is available.
    let etag = "abb7f0ae43ba52cc56233a5ecb4dfa11765f26b1282a18346d811b6a85af19c1";
    // The live-Hub repo-info shape for an LFS file (verified):
    // `blobId` is the LFS *pointer's* git hash; the
    // content's etag is `lfs.sha256`.
    let stub = StubHub::serving(
        NEW_COMMIT,
        vec![serde_json::json!({
            "rfilename": "data.jsonl",
            "blobId": "the-lfs-pointer-git-hash",
            "lfs": {"sha256": etag},
        })],
        b"must not be read\n",
    );
    warm_branch_cache_with_blob(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "data.jsonl",
        etag,
        b"same bytes\n",
    );
    let endpoint = stub.endpoint.clone();
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let path = download_dataset_file(&endpoint, dataset, "main", "data.jsonl")
            .expect("an unchanged etag relinks");
        assert_eq!(std::fs::read(&path).unwrap(), b"same bytes\n");
        assert!(
            path.to_string_lossy().contains(NEW_COMMIT),
            "the served path lives in the new snapshot: {}",
            path.display()
        );
        #[cfg(unix)]
        {
            // hf-hub `make_relative` + Python `_create_symlink`
            // parity: the link target is relative to the link's own
            // directory, so the cache survives being moved.
            let target = std::fs::read_link(&path).unwrap();
            assert!(target.is_relative(), "{target:?}");
            assert_eq!(
                target,
                std::path::PathBuf::from(format!("../../blobs/{etag}"))
            );
        }
    });
    let refs = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        &endpoint,
    )
    .join("datasets--acme--widgets/refs/main");
    assert_eq!(
        std::fs::read_to_string(refs).unwrap(),
        NEW_COMMIT,
        "the ref tracks the new head"
    );
    let requests = stub.requests();
    assert!(
        requests.iter().any(|line| line.contains("/api/datasets/")),
        "the branch was revalidated: {requests:?}"
    );
    assert!(
        requests.iter().all(|line| !line.contains("/resolve/")),
        "an unchanged etag must not download: {requests:?}"
    );
}

/// A dangling snapshot link (an earlier broken relink) must be repaired
/// in place — left alone, `exists` follows the link and reports false,
/// the fresh `symlink` then fails EEXIST, and the cache stays poisoned
/// until someone deletes the link by hand.
#[cfg(unix)]
#[test]
fn relink_repairs_a_dangling_snapshot_link() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(module_path!(), "::relink_repairs_a_dangling_snapshot_link"),
        &[],
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    // The etag is the content's digest; the repaired blob verifies against it.
    let etag = "aa6083f3a3c96f3860a4977f429ed51841511a3716ea3537472fea4365781e2b";
    let stub = StubHub::serving(
        NEW_COMMIT,
        vec![serde_json::json!({"rfilename": "data.jsonl", "lfs": {"sha256": etag}})],
        b"must not be read\n",
    );
    warm_branch_cache_with_blob(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "data.jsonl",
        etag,
        b"repaired\n",
    );
    let pointer = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        &stub.endpoint,
    )
    .join(format!(
        "datasets--acme--widgets/snapshots/{NEW_COMMIT}/data.jsonl"
    ));
    std::fs::create_dir_all(pointer.parent().unwrap()).unwrap();
    std::os::unix::fs::symlink("blobs/nonexistent", &pointer).unwrap();
    assert!(
        std::fs::metadata(&pointer).is_err(),
        "pre-poisoned dangling"
    );
    let endpoint = stub.endpoint.clone();
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let path = download_dataset_file(&endpoint, dataset, "main", "data.jsonl")
            .expect("the dangling link is repaired, not fatal");
        assert_eq!(std::fs::read(&path).unwrap(), b"repaired\n");
    });
    assert!(std::fs::metadata(&pointer).is_ok(), "the link resolves now");
    assert!(
        stub.requests()
            .iter()
            .all(|line| !line.contains("/resolve/")),
        "the repair reuses the blob"
    );
}

/// The real loader fetches the manifest before the trace: after a branch
/// move, re-linking the manifest rewrites the ref to the new head, so the
/// trace's check sees "ref fresh, snapshot entry missing" and must reuse
/// the blob by etag rather than re-download it (two-file
/// ordering probe — the 25 KB manifest must not be the only file the
/// relink ever helps).
#[test]
fn a_second_file_after_the_relink_still_reuses_its_blob() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_second_file_after_the_relink_still_reuses_its_blob"
        ),
        &[],
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    // Each etag is the content's digest, so a relinked blob verifies against
    // the cache entry name when the payload carries no size.
    let etag_manifest = "7021e610a5f62eefd01830fea68e5fa180e8cf017c08ea0890c326b2854ebc96";
    let etag_trace = "ea4f8e5663bf24ef621b5f3bfe0f251e1f9d63d25cfdab35a3ff33ac277d8cc6";
    let stub = StubHub::serving(
        NEW_COMMIT,
        vec![
            serde_json::json!({"rfilename": "h_cua.meta.json", "lfs": {"sha256": etag_manifest}}),
            serde_json::json!({"rfilename": "h_cua.jsonl.zst", "lfs": {"sha256": etag_trace}}),
        ],
        b"must not be read\n",
    );
    warm_branch_cache_with_blob(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "h_cua.meta.json",
        etag_manifest,
        b"manifest\n",
    );
    warm_branch_cache_with_blob(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "h_cua.jsonl.zst",
        etag_trace,
        b"trace\n",
    );
    let endpoint = stub.endpoint.clone();
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let manifest = download_dataset_file(&endpoint, dataset, "main", "h_cua.meta.json")
            .expect("manifest relinks");
        assert_eq!(std::fs::read(&manifest).unwrap(), b"manifest\n");
        // The manifest's relink moved refs/main to the new head; the
        // trace's snapshot entry is still missing.
        let trace = download_dataset_file(&endpoint, dataset, "main", "h_cua.jsonl.zst")
            .expect("the trace relinks too");
        assert_eq!(std::fs::read(&trace).unwrap(), b"trace\n");
    });
    let requests = stub.requests();
    assert!(
        requests.iter().all(|line| !line.contains("/resolve/")),
        "neither file may download: {requests:?}"
    );
    assert_eq!(
        requests
            .iter()
            .filter(|line| line.contains("/api/datasets/"))
            .count(),
        2,
        "one revalidation per file: {requests:?}"
    );
}

#[test]
fn truncated_cached_blob_is_re_downloaded_once() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::truncated_cached_blob_is_re_downloaded_once"
        ),
        &[],
    ) {
        return;
    }
    // The reported defect: a warm cache holds a partial blob and hf-hub's
    // cache-first `get` serves it forever, so the loader parses a truncated
    // record. The Hub's own length, carried by the repo-info payload, detects
    // it before the parse; the blob is re-downloaded once and the run proceeds.
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    let etag = "cc".repeat(32);
    let full = b"{\"id\":\"t1\"}\n{\"id\":\"t2\"}\n";
    let truncated = &full[..9];
    // The ref already names the head, so this is the cache-first path — the
    // one that never re-downloads on its own.
    let stub = StubHub::serving(
        OLD_COMMIT,
        vec![serde_json::json!({
            "rfilename": "traces.jsonl",
            "lfs": {"sha256": etag, "size": full.len()},
        })],
        full,
    );
    warm_branch_cache_with_blob(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "traces.jsonl",
        &etag,
        truncated,
    );
    let endpoint = stub.endpoint.clone();
    with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        let path = download_dataset_file(&endpoint, dataset, "main", "traces.jsonl")
            .expect("a truncated cached blob is repaired");
        assert_eq!(
            std::fs::read(&path).unwrap(),
            full,
            "the repaired file carries the Hub's full content"
        );
    });
    assert!(
        stub.requests()
            .iter()
            .any(|line| line.contains("/resolve/")),
        "the truncated blob must be re-downloaded: {:?}",
        stub.requests()
    );
}

#[test]
fn a_hub_that_keeps_serving_a_short_body_fails_closed() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_hub_that_keeps_serving_a_short_body_fails_closed"
        ),
        &[],
    ) {
        return;
    }
    // The repair is bounded to one attempt. When it still does not produce the
    // Hub's length, the run fails with the cache path and both byte counts
    // rather than parsing a partial file.
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    let etag = "dd".repeat(32);
    let full = b"{\"id\":\"t1\"}\n{\"id\":\"t2\"}\n";
    let truncated = &full[..9];
    let stub = StubHub::serving(
        OLD_COMMIT,
        vec![serde_json::json!({
            "rfilename": "traces.jsonl",
            "lfs": {"sha256": etag, "size": full.len()},
        })],
        truncated,
    );
    warm_branch_cache_with_blob(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "traces.jsonl",
        &etag,
        truncated,
    );
    let endpoint = stub.endpoint.clone();
    let error = with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        download_dataset_file(&endpoint, dataset, "main", "traces.jsonl").unwrap_err()
    });
    let message = error.to_string();
    assert!(
        message.contains(&format!("{} bytes", truncated.len())),
        "the actual size must be named: {message}"
    );
    assert!(
        message.contains(&format!("{} bytes", full.len())),
        "the expected size must be named: {message}"
    );
    assert!(
        message.contains("truncation"),
        "the failure must be identified as truncation: {message}"
    );
    assert!(
        message.contains("traces.jsonl"),
        "the cache entry must be named: {message}"
    );
    // Bounded: one metadata probe and one repair download, not a retry loop.
    let downloads = stub
        .requests()
        .iter()
        .filter(|line| line.contains("/resolve/") && !line.contains("range=bytes=0-0"))
        .count();
    assert_eq!(
        downloads,
        1,
        "exactly one repair attempt: {:?}",
        stub.requests()
    );
}

#[test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
fn a_stalled_hub_times_out_and_serves_the_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_stalled_hub_times_out_and_serves_the_cache"
        ),
        &[],
    ) {
        return;
    }
    // hf-hub's client sets no timeouts; the revalidation carries the
    // oracle's HF_HUB_ETAG_TIMEOUT budget (default 10 s) so a
    // never-answering Hub cannot hang the run (and the process stays
    // SIGTERM-responsive because no call blocks forever).
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    let stub = StubHub::stalled();
    warm_branch_cache_at_endpoint(
        home.path(),
        &stub.endpoint,
        dataset,
        "main",
        OLD_COMMIT,
        "data.jsonl",
        b"x",
    );
    let endpoint = stub.endpoint.clone();
    let started = std::time::Instant::now();
    let path = with_hf_env(
        &[
            ("HF_HOME", home.path().to_str().unwrap()),
            ("HF_HUB_ETAG_TIMEOUT", "1"),
        ],
        || download_dataset_file(&endpoint, dataset, "main", "data.jsonl"),
    )
    .expect("a stalled Hub falls back to the cache");
    let elapsed = started.elapsed();
    assert_eq!(std::fs::read(&path).unwrap(), b"x");
    assert!(
        elapsed < std::time::Duration::from_secs(15),
        "the revalidation must time out, not hang: {elapsed:?}"
    );
}

/// A cache entry whose *parent* directory is a symlink out of the cache must be
/// refused by the repair path, not deleted.
///
/// `remove_file` follows intermediate symlinks, so a leaf check
/// (`symlink_metadata`) does not protect an ancestor: the leaf looks like a
/// regular file while the removal deletes the file the ancestor resolves to.
/// Repair follows intermediate symlinks, so an entry whose parent resolves
/// outside the cache must be refused (fail closed) before any deletion, and the
/// outside file left untouched.
#[cfg(unix)]
#[test]
fn cache_repair_refuses_an_entry_that_resolves_outside_the_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::cache_repair_refuses_an_entry_that_resolves_outside_the_cache"
        ),
        &[],
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let victim = outside.path().join("victim.txt");
    std::fs::write(&victim, b"do not delete\n").unwrap();

    let dataset = "acme/widgets";
    let stub = StubHub::serving_with_failed_download(
        NEW_COMMIT,
        vec![serde_json::json!({"rfilename": "sub/victim.txt", "size": 4096})],
    );
    let repo_dir = aiperf_workloads::dataset::huggingface::hf_hub_cache_path_for_endpoint(
        &home.path().join("hub"),
        &stub.endpoint,
    )
    .join("datasets--acme--widgets");
    std::fs::create_dir_all(repo_dir.join("refs")).unwrap();
    std::fs::write(repo_dir.join("refs/main"), NEW_COMMIT).unwrap();
    let snapshot = repo_dir.join("snapshots").join(NEW_COMMIT);
    std::fs::create_dir_all(&snapshot).unwrap();
    // A nested file path whose parent is a symlink to a directory outside the
    // cache: the leaf is a regular file, so only an ancestor-aware containment
    // check can refuse it.
    std::os::unix::fs::symlink(outside.path(), snapshot.join("sub")).unwrap();

    // The Hub reports a length different from the outside victim. Repair
    // would delete a stale cache entry, but an entry resolving outside the
    // cache must be refused before any deletion. The repair download also
    // fails, so only the filesystem assertion proves the victim is preserved.
    let endpoint = stub.endpoint.clone();
    let result = with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
        download_dataset_file(&endpoint, dataset, "main", "sub/victim.txt")
    });
    assert!(
        result.is_err(),
        "an entry resolving outside the cache must be refused, not repaired"
    );
    assert_eq!(
        std::fs::read(&victim).unwrap(),
        b"do not delete\n",
        "the repair path deleted or replaced a file outside the cache"
    );
}

/// A Hub-supplied file path that is absolute or contains `..` is refused before
/// it reaches the cache or the network.
#[test]
fn a_hub_file_path_outside_the_repository_is_refused() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_hub_file_path_outside_the_repository_is_refused"
        ),
        &[],
    ) {
        return;
    }
    let home = tempfile::tempdir().unwrap();
    let dataset = "acme/widgets";
    let stub = StubHub::serving(NEW_COMMIT, vec![], b"must not be read\n");
    let endpoint = stub.endpoint.clone();
    for path in [
        "/etc/passwd",
        "../../../etc/passwd",
        "data/../../escape.jsonl",
    ] {
        let result = with_hf_env(&[("HF_HOME", home.path().to_str().unwrap())], || {
            download_dataset_file(&endpoint, dataset, "main", path)
        });
        assert!(
            result.is_err(),
            "path {path:?} must be refused as outside the repository"
        );
    }
}

#[test]
fn single_file_fetch_resolves_a_nested_path_with_the_env_token() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::single_file_fetch_resolves_a_nested_path_with_the_env_token"
        ),
        &[],
    ) {
        return;
    }
    // AgentPerf v2 parity: `hf_hub_download(repo, "<model>/<side>.dag.jsonl",
    // repo_type="dataset")` with the `HF_TOKEN` a gated repository needs. The
    // stub stands in for the gated Hub; no real network is touched.
    let home = tempfile::tempdir().unwrap();
    let dataset = "ArtificialAnalysis/agentperf-v2";
    let path = "glm-5.3-flash/public.dag.jsonl";
    let stub = StubHub::serving(
        NEW_COMMIT,
        vec![serde_json::json!({"rfilename": path})],
        b"{\"session_id\":\"s\",\"turns\":[]}\n",
    );
    let endpoint = stub.endpoint.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    with_hf_env(
        &[
            ("HF_HOME", home.path().to_str().unwrap()),
            ("HF_TOKEN", "hf_test_canary"),
        ],
        || {
            let file = runtime
                .block_on(aiperf_workloads::dataset::huggingface::fetch_dataset_file(
                    &endpoint, dataset, None, path,
                ))
                .expect("the single file downloads");
            assert_eq!(
                std::fs::read(&file.local_path).unwrap(),
                b"{\"session_id\":\"s\",\"turns\":[]}\n"
            );
            assert_eq!(file.commit.as_deref(), Some(NEW_COMMIT));
            assert!(
                file.local_path
                    .ends_with(format!("snapshots/{NEW_COMMIT}/{path}")),
                "{}",
                file.local_path.display()
            );
            let requests = stub.requests();
            let downloads: Vec<&String> = requests
                .iter()
                .filter(|line| line.contains(&format!("/resolve/main/{path}")))
                .collect();
            assert!(!downloads.is_empty(), "{requests:?}");
            assert!(
                requests
                    .iter()
                    .all(|line| line.ends_with("[authorization=Bearer hf_test_canary]")),
                "every Hub request must carry the HF_TOKEN bearer: {requests:?}"
            );
        },
    );
}
