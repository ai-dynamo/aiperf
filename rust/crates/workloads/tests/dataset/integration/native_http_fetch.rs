// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native HTTP dataset redirect, cache, and status boundary proofs.

use aiperf_workloads::dataset::{
    error::DatasetError,
    fetch::{DatasetFetcher, HttpDatasetFetcher},
};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[test]
fn refused_userinfo_redirect_never_retries_redacted_location() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::refused_userinfo_redirect_never_retries_redacted_location"
        ),
        &[],
    ) {
        return;
    }
    // An empty NETRC is a path that cannot open, so the ambient home file
    // is never consulted.
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let destination_attempt = tokio::spawn(async move {
            tokio::time::timeout(Duration::from_millis(300), destination.accept())
                .await
                .is_ok()
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut first, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            assert!(first.read(&mut request).await.unwrap() > 0);
            first
                .write_all(format!("HTTP/1.1 302 Found\r\nLocation: http://user:pass@{destination_address}/steal?token=private-location\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                .await
                .unwrap();
            drop(first);
            if let Ok(Ok((mut second, _))) =
                tokio::time::timeout(Duration::from_millis(300), origin.accept()).await
            {
                assert!(second.read(&mut request).await.unwrap() > 0);
                second
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nwrong")
                    .await
                    .unwrap();
                true
            } else {
                false
            }
        });
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let cache_key = "refused-userinfo-redirect";
        let error = fetcher
            .fetch(&format!("http://{origin_address}/dataset"), cache_key, None)
            .await
            .expect_err("refused cross-origin redirect must fail");
        assert!(!format!("{error}").contains("private-location"));
        assert!(!fetcher.probe_cache_path(cache_key).exists(), "refusal must not populate cache");
        assert!(!origin_server.await.unwrap(), "dataset retried redacted Location");
        assert!(!destination_attempt.await.unwrap());
    });
}

/// A rejected network reply must not become a permanent cache answer. The
/// surviving revisioned path keeps writes caller-owned and retains the original
/// version-1 sidecar shape, without dormant expiry metadata.
#[test]
fn revisioned_http_reads_only_persist_after_acceptance() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::revisioned_http_reads_only_persist_after_acceptance"
        ),
        &[
            ("NETRC", Some("")),
            ("AIPERF_HTTP_TRUST_ENV", Some("false")),
        ],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let address = scripted_origin(vec![
            b"HTTP/1.1 200 OK\r\nx-revision: rev-1\r\nContent-Length: 3\r\nConnection: close\r\n\r\nbad",
            b"HTTP/1.1 200 OK\r\nx-revision: rev-1\r\nContent-Length: 4\r\nConnection: close\r\n\r\ngood",
        ])
        .await;
        let cache = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache.path());
        let url = format!("http://{address}/rows");
        let key = "accepted-revisioned-page";
        let refused = fetcher
            .fetch_retrying_revisioned(&url, Some(key), None)
            .await
            .unwrap();
        assert_eq!(refused.bytes.unwrap().as_ref(), b"bad");
        assert_eq!(refused.revision.as_deref(), Some("rev-1"));
        assert!(!refused.from_cache);
        assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);

        let accepted = fetcher
            .fetch_retrying_revisioned(&url, Some(key), None)
            .await
            .unwrap();
        assert_eq!(accepted.revision.as_deref(), Some("rev-1"));
        assert!(!accepted.from_cache);
        let bytes = accepted.bytes.unwrap();
        assert_eq!(bytes.as_ref(), b"good");
        assert_eq!(std::fs::read_dir(cache.path()).unwrap().count(), 0);
        fetcher.persist_cache_entry(key, &bytes).await.unwrap();
        let path = fetcher.probe_cache_path(key);
        let sidecar: serde_json::Value =
            serde_json::from_slice(&std::fs::read(path.with_extension("json")).unwrap()).unwrap();
        let mut keys: Vec<_> = sidecar
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["sha256", "size_bytes", "version"]);
        assert_eq!(sidecar["version"], 1);
        assert_eq!(sidecar["size_bytes"], 4);

        // The scripted server is exhausted; only a genuine cache hit can succeed.
        let cached = fetcher
            .fetch_retrying_revisioned(&url, Some(key), None)
            .await
            .unwrap();
        assert!(cached.from_cache);
        assert_eq!(cached.revision, None);
        assert_eq!(cached.bytes.unwrap().as_ref(), b"good");
    });
}

/// Serve `responses` in order, one per connection, on a loopback port.
async fn scripted_origin(responses: Vec<&'static [u8]>) -> std::net::SocketAddr {
    let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = origin.local_addr().unwrap();
    tokio::spawn(async move {
        for response in responses {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            stream.write_all(response).await.unwrap();
        }
    });
    address
}

/// Serve `responses` in order, one per connection, and return the request text
/// each connection carried.
async fn scripted_origin_capturing(
    responses: Vec<&'static [u8]>,
) -> (std::net::SocketAddr, tokio::task::JoinHandle<Vec<String>>) {
    let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = origin.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let mut requests = Vec::new();
        for response in responses {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let size = stream.read(&mut request).await.expect("read request");
            requests.push(String::from_utf8_lossy(&request[..size]).into_owned());
            stream.write_all(response).await.unwrap();
        }
        requests
    });
    (address, handle)
}

#[test]
fn per_request_body_cap_rejects_declared_and_chunked_overflow_without_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::per_request_body_cap_rejects_declared_and_chunked_overflow_without_cache"
        ),
        &[
            ("NETRC", Some("")),
            ("AIPERF_DATASET_ACCEPT_ENCODING", None),
        ],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        for response in [
            &b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nok"[..],
            &b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n3\r\nabc\r\n3\r\ndef\r\n0\r\n\r\n"[..],
        ] {
            let address = scripted_origin(vec![response]).await;
            let cache = tempfile::tempdir().unwrap();
            let fetcher = HttpDatasetFetcher::new(cache.path());
            let url = format!("http://{address}/metadata");
            let error = fetcher
                .fetch_retrying(&url, Some("metadata"), None, Some(4))
                .await
                .unwrap_err();
            assert!(matches!(error, DatasetError::ResponseBodyLimit(_)), "{error}");
            assert!(fetcher.cached_bytes_by_key("metadata", 4).is_none());
            assert!(fetcher.probe_cache_path("metadata").metadata().is_err());
        }
    });
}

#[test]
fn per_request_body_cap_accepts_the_exact_limit_and_leaves_data_policy_unchanged() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::per_request_body_cap_accepts_the_exact_limit_and_leaves_data_policy_unchanged"
        ),
        &[
            ("NETRC", Some("")),
            ("AIPERF_DATASET_ACCEPT_ENCODING", None),
        ],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let address = scripted_origin(vec![
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\nmeta",
            b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nnormal",
        ])
        .await;
        let cache = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache.path());
        let url = format!("http://{address}/metadata");
        let bytes = fetcher
            .fetch_retrying(&url, Some("metadata"), None, Some(4))
            .await
            .unwrap();
        assert_eq!(bytes.as_ref(), b"meta");
        assert_eq!(
            fetcher.cached_bytes_by_key("metadata", 4).unwrap().as_ref(),
            b"meta"
        );
        let data = fetcher.fetch_uncached(&url, None, None).await.unwrap();
        assert_eq!(data.as_ref(), b"normal");
    });
}

#[test]
fn http_status_failures_are_typed_and_uncached_fetches_never_touch_the_cache() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::http_status_failures_are_typed_and_uncached_fetches_never_touch_the_cache"
        ),
        &[],
    ) {
        return;
    }
    // An empty NETRC is a path that cannot open, so the ambient home file
    // is never consulted.
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let address = scripted_origin(vec![
            b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nfirst",
            b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nsecond",
        ])
        .await;
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let url = format!("http://{address}/search");
        let error = fetcher
            .fetch_uncached(&url, None, None)
            .await
            .expect_err("404 must fail");
        assert!(
            matches!(error, DatasetError::HttpStatus { status: 404, .. }),
            "{error:?}"
        );
        assert_eq!(
            &fetcher.fetch_uncached(&url, None, None).await.unwrap()[..],
            b"first"
        );
        // A second uncached fetch goes back to the origin, not a cache.
        assert_eq!(
            &fetcher.fetch_uncached(&url, None, None).await.unwrap()[..],
            b"second"
        );
        assert_eq!(
            std::fs::read_dir(cache_dir.path()).map_or(0, Iterator::count),
            0
        );
    });
}

#[test]
fn failed_fetch_writes_no_cache_then_success_is_cached_and_reused() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::failed_fetch_writes_no_cache_then_success_is_cached_and_reused"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (address, origin) = scripted_origin_capturing(vec![
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 11\r\nConnection: close\r\n\r\nunavailable",
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ngood",
        ])
        .await;
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let url = format!("http://{address}/dataset");
        let cache_key = "failure-then-success";
        let error = fetcher
            .fetch(&url, cache_key, None)
            .await
            .expect_err("the origin's 503 must fail");
        assert!(
            matches!(
                &error,
                DatasetError::HttpStatus { status: 503, error_type, .. }
                    if error_type == "Service Unavailable"
            ),
            "{error:?}"
        );
        assert!(!fetcher.probe_cache_path(cache_key).exists());
        assert_eq!(std::fs::read_dir(cache_dir.path()).unwrap().count(), 0);

        assert_eq!(&fetcher.fetch(&url, cache_key, None).await.unwrap()[..], b"good");
        assert!(fetcher.probe_cache_path(cache_key).exists());
        assert_eq!(origin.await.unwrap().len(), 2, "one failure and one success");

        // The origin is exhausted, so only the verified cache can serve this.
        assert_eq!(&fetcher.fetch(&url, cache_key, None).await.unwrap()[..], b"good");
    });
}

#[test]
fn cancelling_a_fetch_drops_the_result_without_caching_it() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::cancelling_a_fetch_drops_the_result_without_caching_it"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        use std::sync::Arc;
        use tokio::sync::Notify;

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let first_received = Arc::new(Notify::new());
        let release_first = Arc::new(Notify::new());
        let first_job_completed = Arc::new(Notify::new());
        let origin = {
            let first_received = Arc::clone(&first_received);
            let release_first = Arc::clone(&release_first);
            tokio::spawn(async move {
                let (mut first, _) = listener.accept().await.unwrap();
                let mut request = [0; 4096];
                assert!(first.read(&mut request).await.unwrap() > 0);
                first_received.notify_one();
                release_first.notified().await;
                first
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nfirst",
                    )
                    .await
                    .unwrap();
                drop(first);

                let (mut second, _) = listener.accept().await.unwrap();
                assert!(second.read(&mut request).await.unwrap() > 0);
                second
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nsecond",
                    )
                    .await
                    .unwrap();
            })
        };

        let cache_dir = tempfile::tempdir().unwrap();
        let url = format!("http://{address}/dataset");
        let fetcher = HttpDatasetFetcher::new(cache_dir.path())
            .with_job_completion_for_test(url.clone(), Arc::clone(&first_job_completed));
        let pending = {
            let fetcher = fetcher.clone();
            let url = url.clone();
            tokio::spawn(async move { fetcher.fetch(&url, "cancelled-fetch", None).await })
        };
        tokio::time::timeout(Duration::from_secs(5), first_received.notified())
            .await
            .expect("the first request must reach the origin");
        pending.abort();
        assert!(pending.await.unwrap_err().is_cancelled());
        assert!(!fetcher.probe_cache_path("cancelled-fetch").exists());

        // Completing the abandoned worker reply cannot run the caller's cache
        // write. A subsequent caller fetches and persists its own body instead.
        release_first.notify_one();
        tokio::time::timeout(Duration::from_secs(5), first_job_completed.notified())
            .await
            .expect("the abandoned worker reply must finish before checking cache custody");
        assert!(!fetcher.probe_cache_path("cancelled-fetch").exists());
        assert_eq!(
            &fetcher.fetch(&url, "cancelled-fetch", None).await.unwrap()[..],
            b"second"
        );
        origin.await.unwrap();
        assert_eq!(
            &fetcher.fetch(&url, "cancelled-fetch", None).await.unwrap()[..],
            b"second"
        );
    });
}

#[test]
fn safe_cross_origin_dataset_get_follows_without_bogus_cache_bytes() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::safe_cross_origin_dataset_get_follows_without_bogus_cache_bytes"
        ),
        &[],
    ) {
        return;
    }
    // An empty NETRC is a path that cannot open, so the ambient home file
    // is never consulted.
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let destination_server = tokio::spawn(async move {
            let (mut stream, _) = tokio::time::timeout(Duration::from_secs(2), destination.accept())
                .await
                .expect("dataset redirect destination")
                .unwrap();
            let mut request = [0; 4096];
            let size = stream.read(&mut request).await.unwrap();
            let headers = String::from_utf8_lossy(&request[..size]).to_ascii_lowercase();
            assert!(headers.starts_with("get /final http/1.1"));
            assert!(!headers.contains("authorization:"));
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nright")
                .await
                .unwrap();
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            assert!(stream.read(&mut request).await.unwrap() > 0);
            stream
                .write_all(format!("HTTP/1.1 302 Found\r\nLocation: http://{destination_address}/final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                .await
                .unwrap();
            drop(stream);
            tokio::time::timeout(Duration::from_millis(300), origin.accept())
                .await
                .is_ok()
        });
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let cache_key = "followed-dataset-redirect";
        let bytes = fetcher
            .fetch(&format!("http://{origin_address}/dataset"), cache_key, None)
            .await
            .expect("safe dataset redirect");
        assert_eq!(bytes.as_ref(), b"right");
        assert_eq!(std::fs::read(fetcher.probe_cache_path(cache_key)).unwrap(), b"right");
        destination_server.await.unwrap();
        assert!(!origin_server.await.unwrap(), "dataset retried origin after redirect");
    });
}

/// A cache hit is served only while its bytes still match the recorded digest.
/// A same-length corruption passes a size check, so the digest decides: the
/// fetcher downloads the entry again instead of serving bytes it cannot vouch for.
#[test]
fn corrupted_cache_bytes_are_downloaded_again() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::corrupted_cache_bytes_are_downloaded_again"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let address = scripted_origin(vec![
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nright",
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nfresh",
        ])
        .await;
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let url = format!("http://{address}/dataset");
        let cache_key = "corrupted-entry";
        assert_eq!(
            fetcher.fetch(&url, cache_key, None).await.unwrap().as_ref(),
            b"right"
        );
        // Same length, different bytes: only the recorded sha256 can tell.
        std::fs::write(fetcher.probe_cache_path(cache_key), b"wrong").unwrap();
        assert_eq!(
            fetcher.fetch(&url, cache_key, None).await.unwrap().as_ref(),
            b"fresh"
        );
        assert_eq!(
            std::fs::read(fetcher.probe_cache_path(cache_key)).unwrap(),
            b"fresh"
        );
    });
}

/// The `Authorization` value a raw request head carries, matched by a
/// case-insensitive header name.
fn authorization_header(request: &str) -> Option<String> {
    request.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("authorization")
            .then(|| value.trim().to_string())
    })
}

/// Serve one request, answering 200 with `body` only when it carries
/// `Authorization: Basic dXNlcjpwYXNz`, and report whether it did.
async fn basic_auth_origin(
    body: &'static [u8],
) -> (std::net::SocketAddr, tokio::task::JoinHandle<bool>) {
    let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = origin.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let (mut stream, _) = origin.accept().await.unwrap();
        let mut request = [0; 4096];
        let size = stream.read(&mut request).await.unwrap();
        let authorized = authorization_header(&String::from_utf8_lossy(&request[..size]))
            .as_deref()
            == Some("Basic dXNlcjpwYXNz");
        let response = if authorized {
            format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
        } else {
            "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                .to_string()
        };
        stream.write_all(response.as_bytes()).await.unwrap();
        stream.write_all(body).await.unwrap();
        authorized
    });
    (address, handle)
}

/// The oracle's public-dataset client is an `AioHttpClient` built without an
/// explicit `trust_env`, so it uses `AioHttpDefaults.TRUST_ENV`
/// (the oracle's `aiohttp_client` module) — `False` by default
/// (the oracle's `environment` module). With the opt-in enabled,
/// aiohttp applies the `~/.netrc` entry for the download host as RFC 7617
/// Basic auth, and the native fetcher must send the same credential.
#[test]
fn netrc_basic_credentials_reach_the_dataset_origin_when_opted_in() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::netrc_basic_credentials_reach_the_dataset_origin_when_opted_in"
        ),
        &[],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (address, origin) = basic_auth_origin(b"dataset").await;
        let directory = tempfile::tempdir().unwrap();
        let netrc = directory.path().join("netrc");
        std::fs::write(&netrc, "machine 127.0.0.1 login user password pass\n").unwrap();
        let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", &netrc);
        let _trust =
            aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch_uncached(&format!("http://{address}/dataset.jsonl"), None, None)
            .await
            .expect("a netrc-authenticated dataset download must succeed");
        assert_eq!(bytes.as_ref(), b"dataset");
        assert!(
            origin.await.unwrap(),
            "the dataset origin must receive the netrc Basic credential"
        );
    });
}

/// The credential boundary fails closed: without the ambient opt-in, the same
/// netrc entry and the same origin must NOT authenticate. This is the oracle's
/// default, so a user's `default` entry never leaks to a public dataset host.
#[test]
fn netrc_credentials_are_absent_without_the_trust_env_opt_in() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::netrc_credentials_are_absent_without_the_trust_env_opt_in"
        ),
        &[],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (address, origin) = basic_auth_origin(b"").await;
        let directory = tempfile::tempdir().unwrap();
        let netrc = directory.path().join("netrc");
        std::fs::write(&netrc, "machine 127.0.0.1 login user password pass\n").unwrap();
        let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", &netrc);
        let _trust = aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_HTTP_TRUST_ENV");
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let error = fetcher
            .fetch_uncached(&format!("http://{address}/dataset.jsonl"), None, None)
            .await
            .expect_err("an unopted download must not authenticate");
        assert!(
            matches!(error, DatasetError::HttpStatus { status: 401, .. }),
            "{error:?}"
        );
        assert!(
            !origin.await.unwrap(),
            "no ambient credential may be sent without the opt-in"
        );
    });
}

/// The netrc credential is scoped to the authored origin: a redirect to a
/// different origin drops it with the rest of the request headers and never
/// restores it, so a server-chosen hop cannot harvest the ambient credential.
#[test]
fn netrc_credentials_are_dropped_on_a_foreign_redirect_hop() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::netrc_credentials_are_dropped_on_a_foreign_redirect_hop"
        ),
        &[],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let destination = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination_address = destination.local_addr().unwrap();
        let destination_server = tokio::spawn(async move {
            let (mut stream, _) = destination.accept().await.unwrap();
            let mut request = [0; 4096];
            let size = stream.read(&mut request).await.unwrap();
            let head = String::from_utf8_lossy(&request[..size]).to_ascii_lowercase();
            assert!(
                !head.contains("authorization:"),
                "the ambient credential must not follow a foreign hop: {head}"
            );
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nright",
                )
                .await
                .unwrap();
        });
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin_address = origin.local_addr().unwrap();
        let origin_server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let size = stream.read(&mut request).await.unwrap();
            let saw_credential =
                authorization_header(&String::from_utf8_lossy(&request[..size])).is_some();
            stream
                .write_all(format!("HTTP/1.1 302 Found\r\nLocation: http://{destination_address}/final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes())
                .await
                .unwrap();
            saw_credential
        });
        let directory = tempfile::tempdir().unwrap();
        let netrc = directory.path().join("netrc");
        std::fs::write(&netrc, "machine 127.0.0.1 login user password pass\n").unwrap();
        let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", &netrc);
        let _trust =
            aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch_uncached(&format!("http://{origin_address}/dataset.jsonl"), None, None)
            .await
            .expect("a safe cross-origin redirect must be followed");
        assert_eq!(bytes.as_ref(), b"right");
        assert!(
            origin_server.await.unwrap(),
            "the authored origin must receive the netrc credential"
        );
        destination_server.await.unwrap();
    });
}

/// With the opt-in enabled but no netrc entry for the host the same origin
/// denies the download, so the credential — not some other channel — is what
/// authenticates it.
#[test]
fn a_dataset_download_without_a_netrc_entry_stays_unauthenticated() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_dataset_download_without_a_netrc_entry_stays_unauthenticated"
        ),
        &[],
    ) {
        return;
    }
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (address, origin) = basic_auth_origin(b"").await;
        let directory = tempfile::tempdir().unwrap();
        let absent = directory.path().join("absent-netrc");
        let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", &absent);
        let _trust =
            aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let error = fetcher
            .fetch_uncached(&format!("http://{address}/dataset.jsonl"), None, None)
            .await
            .expect_err("an unauthenticated download must fail");
        assert!(
            matches!(error, DatasetError::HttpStatus { status: 401, .. }),
            "{error:?}"
        );
        assert!(!origin.await.unwrap(), "no credential may be invented");
    });
}

/// Read one full request head from a keep-alive stream.
async fn read_keepalive_request(stream: &mut tokio::net::TcpStream, buffered: &mut Vec<u8>) {
    loop {
        if let Some(end) = buffered.windows(4).position(|window| window == b"\r\n\r\n") {
            buffered.drain(..end + 4);
            return;
        }
        let mut chunk = [0; 4096];
        let size = stream.read(&mut chunk).await.expect("read request");
        assert!(size > 0, "client closed the keep-alive connection");
        buffered.extend_from_slice(&chunk[..size]);
    }
}

/// Two sequential downloads to the same origin share one keep-alive
/// connection: the shared worker keeps the transport's connection pool alive
/// between calls instead of rebuilding a runtime and transport per request.
#[test]
fn sequential_downloads_reuse_one_connection() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::sequential_downloads_reuse_one_connection"
        ),
        &[],
    ) {
        return;
    }
    // An empty NETRC is a path that cannot open, so the ambient home file
    // is never consulted.
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffered = Vec::new();
            for _ in 0..2 {
                read_keepalive_request(&mut stream, &mut buffered).await;
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nfirst")
                    .await
                    .unwrap();
            }
            // A second connection would land here instead of being reused.
            tokio::time::timeout(Duration::from_millis(300), listener.accept())
                .await
                .is_err()
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let url = format!("http://{address}/dataset");
        assert_eq!(
            fetcher
                .fetch_uncached(&url, None, None)
                .await
                .unwrap()
                .as_ref(),
            b"first"
        );
        assert_eq!(
            fetcher
                .fetch_uncached(&url, None, None)
                .await
                .unwrap()
                .as_ref(),
            b"first"
        );
        assert!(
            server.await.unwrap(),
            "the second download must reuse the first connection"
        );
    });
}

/// A transient failure on the capped-prefix path is retried, and the retry
/// still carries the same `Range`.
///
/// `fetch_prefix` is an ordinary external GET and carries a retry policy, so
/// one `503` does not fail the whole capped whole-document load. Every
/// attempt re-issues the same GET, so retrying is safe. The second assertion
/// matters as much as the first: a retry that degraded into a bare GET would be
/// answered `200` with the whole body, so the range must survive the retry.
/// `Retry-After: 0` keeps the test off the real backoff clock.
#[test]
fn a_transient_prefix_failure_is_retried_with_the_same_range() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_transient_prefix_failure_is_retried_with_the_same_range"
        ),
        &[],
    ) {
        return;
    }
    // An empty NETRC is a path that cannot open, so the ambient home file
    // is never consulted.
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (address, server) = scripted_origin_capturing(vec![
            b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/100\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbody",
        ])
        .await;
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let url = format!("http://{address}/dataset.json");
        let bytes = fetcher
            .fetch_prefix(&url, "retried-prefix", None, 4)
            .await
            .expect("a transient 503 on the prefix path must be retried");
        assert_eq!(&bytes[..], b"body");

        let requests = server.await.unwrap();
        assert_eq!(
            requests.len(),
            2,
            "the 503 must be followed by exactly one retry: {requests:?}"
        );
        for request in &requests {
            assert!(
                request.to_ascii_lowercase().contains("range: bytes=0-3"),
                "every attempt must carry the range, got: {request}"
            );
        }
    });
}

/// The `AIPERF_DATASET_ACCEPT_ENCODING` opt-in reaches the wire through the
/// real dataset lane — `FetchWorker::spawn` -> `run_fetch_worker` ->
/// `with_dataset_accept_gzip` — not only through a transport configured
/// directly in a test. A wiring regression between the env read and the
/// transport would leave the http-wire suite green, so this pins the seam.
#[test]
fn dataset_accept_encoding_env_reaches_the_wire() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_accept_encoding_env_reaches_the_wire"
        ),
        &[],
    ) {
        return;
    }
    // An empty NETRC is a path that cannot open, so the ambient home file
    // is never consulted.
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding = aiperf_test_support::env_guard::EnvVarRestore::set(
        "AIPERF_DATASET_ACCEPT_ENCODING",
        "gzip",
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = Vec::new();
            loop {
                let mut chunk = [0; 4096];
                let size = stream.read(&mut chunk).await.unwrap();
                assert!(size > 0, "client closed before sending a request head");
                request.extend_from_slice(&chunk[..size]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nrows!",
                )
                .await
                .unwrap();
            String::from_utf8(request).unwrap().to_ascii_lowercase()
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch(
                &format!("http://{address}/rows"),
                "env-accept-encoding",
                None,
            )
            .await
            .unwrap();
        assert_eq!(&bytes[..], b"rows!");
        let head = server.await.unwrap();
        assert!(
            head.lines()
                .any(|line| line.trim() == "accept-encoding: gzip"),
            "the dataset lane must send the opted-in coding: {head}"
        );
    });
}

/// The default (no opt-in) path through the real dataset lane sends no
/// `Accept-Encoding` at all, matching the reference client.
#[test]
fn dataset_accept_encoding_default_sends_no_coding_end_to_end() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_accept_encoding_default_sends_no_coding_end_to_end"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_DATASET_ACCEPT_ENCODING");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = Vec::new();
            loop {
                let mut chunk = [0; 4096];
                let size = stream.read(&mut chunk).await.unwrap();
                assert!(size > 0, "client closed before sending a request head");
                request.extend_from_slice(&chunk[..size]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\nrows!",
                )
                .await
                .unwrap();
            String::from_utf8(request).unwrap().to_ascii_lowercase()
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch(&format!("http://{address}/rows"), "default-coding", None)
            .await
            .unwrap();
        assert_eq!(&bytes[..], b"rows!");
        let head = server.await.unwrap();
        assert!(
            !head
                .lines()
                .any(|line| line.trim_start().starts_with("accept-encoding:")),
            "the default path must send no Accept-Encoding: {head}"
        );
    });
}

/// The byte-range guarantee holds through the real lane, not only the
/// transport: `fetch_prefix` with the opt-in set keeps identity and still
/// carries `Range`.
#[test]
fn dataset_accept_encoding_range_keeps_identity_end_to_end() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_accept_encoding_range_keeps_identity_end_to_end"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding = aiperf_test_support::env_guard::EnvVarRestore::set(
        "AIPERF_DATASET_ACCEPT_ENCODING",
        "gzip",
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = Vec::new();
            loop {
                let mut chunk = [0; 4096];
                let size = stream.read(&mut chunk).await.unwrap();
                assert!(size > 0, "client closed before sending a request head");
                request.extend_from_slice(&chunk[..size]);
                if request.windows(4).any(|window| window == b"\r\n\r\n") {
                    break;
                }
            }
            stream
                .write_all(
                    b"HTTP/1.1 206 Partial Content\r\nContent-Range: bytes 0-3/100\r\n\
                      Content-Length: 4\r\nConnection: close\r\n\r\nbody",
                )
                .await
                .unwrap();
            String::from_utf8(request).unwrap().to_ascii_lowercase()
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch_prefix(&format!("http://{address}/rows"), "range-coding", None, 4)
            .await
            .unwrap();
        assert_eq!(&bytes[..], b"body");
        let head = server.await.unwrap();
        assert!(
            head.lines()
                .any(|line| line.trim_start().starts_with("range: bytes=0-3")),
            "the prefix fetch must carry its range: {head}"
        );
        assert!(
            !head
                .lines()
                .any(|line| line.trim_start().starts_with("accept-encoding:")),
            "a ranged dataset download must not advertise a coding: {head}"
        );
    });
}

/// A response that declares a coding the decoder does not inflate must fail
/// closed instead of caching compressed bytes under the URL key. The transport
/// decodes exactly `gzip` (the whole-value gate), so `gzip, identity` passes
/// through compressed; the lane refuses it before persisting.
#[test]
fn dataset_download_rejects_an_undecodable_content_encoding() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_download_rejects_an_undecodable_content_encoding"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_DATASET_ACCEPT_ENCODING");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Encoding: gzip, identity\r\n\
                      Content-Length: 4\r\nConnection: close\r\n\r\nraw!",
                )
                .await
                .unwrap();
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let error = fetcher
            .fetch(
                &format!("http://{address}/rows"),
                "undecodable-coding",
                None,
            )
            .await
            .expect_err("an undecodable coding must fail closed");
        assert!(
            matches!(
                &error,
                DatasetError::Download(download)
                    if download.error_type == "ProtocolError"
                        && download.message.contains("Content-Encoding")
            ),
            "expected a structured protocol download error, got {error:?}"
        );
        assert!(
            error.to_string().contains("Content-Encoding"),
            "the diagnostic must name the coding: {error}"
        );
        server.await.unwrap();
    });
}

/// The fail-closed coding check is not specific to `fetch`: `fetch_retrying`
/// reaches the same `fetch_once` gate and must refuse a coding the decoder
/// cannot inflate instead of caching compressed bytes.
#[test]
fn dataset_retrying_rejects_an_undecodable_content_encoding() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_retrying_rejects_an_undecodable_content_encoding"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_DATASET_ACCEPT_ENCODING");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Encoding: br\r\n\
                      Content-Length: 4\r\nConnection: close\r\n\r\nraw!",
                )
                .await
                .unwrap();
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let error = fetcher
            .fetch_retrying(
                &format!("http://{address}/rows"),
                Some("retrying-undecodable-coding"),
                None,
                None,
            )
            .await
            .expect_err("an undecodable coding must fail closed on the retrying path");
        assert!(
            matches!(
                &error,
                DatasetError::Download(download)
                    if download.error_type == "ProtocolError"
                        && download.message.contains("Content-Encoding")
            ),
            "expected a structured protocol download error, got {error:?}"
        );
        assert!(
            error.to_string().contains("Content-Encoding"),
            "the diagnostic must name the coding: {error}"
        );
        server.await.unwrap();
    });
}

/// `fetch_prefix` also reaches the shared gate: a ranged response that declares
/// an undecodable coding fails closed rather than caching compressed bytes.
#[test]
fn dataset_prefix_rejects_an_undecodable_content_encoding() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_prefix_rejects_an_undecodable_content_encoding"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_DATASET_ACCEPT_ENCODING");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            stream
                .write_all(
                    b"HTTP/1.1 206 Partial Content\r\nContent-Encoding: zstd\r\n\
                      Content-Range: bytes 0-3/100\r\nContent-Length: 4\r\n\
                      Connection: close\r\n\r\nraw!",
                )
                .await
                .unwrap();
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let error = fetcher
            .fetch_prefix(
                &format!("http://{address}/rows"),
                "prefix-undecodable-coding",
                None,
                4,
            )
            .await
            .expect_err("an undecodable coding must fail closed on the prefix path");
        assert!(
            matches!(
                &error,
                DatasetError::Download(download)
                    if download.error_type == "ProtocolError"
                        && download.message.contains("Content-Encoding")
            ),
            "expected a structured protocol download error, got {error:?}"
        );
        assert!(
            error.to_string().contains("Content-Encoding"),
            "the diagnostic must name the coding: {error}"
        );
        server.await.unwrap();
    });
}

/// Known residual gap: a non-UTF8
/// `Content-Encoding` is dropped from the response-header map, so the
/// fail-closed gate sees no coding and the body is cached still compressed.
/// Pinning the current behaviour makes a future fix detectable.
#[test]
fn dataset_download_passes_a_non_utf8_content_encoding_through_compressed() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_download_passes_a_non_utf8_content_encoding_through_compressed"
        ),
        &[],
    ) {
        return;
    }
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_DATASET_ACCEPT_ENCODING");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            let mut response =
                b"HTTP/1.1 200 OK\r\nContent-Encoding: \xff\r\nContent-Length: 4\r\n\
                  Connection: close\r\n\r\n"
                    .to_vec();
            response.extend_from_slice(b"raw!");
            stream.write_all(&response).await.unwrap();
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch(&format!("http://{address}/rows"), "non-utf8-coding", None)
            .await
            .expect("a non-UTF8 coding is invisible to the gate today");
        assert_eq!(
            &bytes[..],
            b"raw!".as_slice(),
            "the body is passed through still compressed, not rejected"
        );
        server.await.unwrap();
    });
}

/// Known residual gap: a repeated
/// `Content-Encoding` line is collapsed last-wins, so `br` then `gzip` makes the
/// decoder inflate one gzip layer and the lane cache the still-`br` remainder.
/// Pinning the current behaviour makes a future fix detectable.
#[test]
fn dataset_download_collapses_a_repeated_content_encoding_last_wins() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_download_collapses_a_repeated_content_encoding_last_wins"
        ),
        &[],
    ) {
        return;
    }
    use std::io::Write as _;

    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let _coding =
        aiperf_test_support::env_guard::EnvVarRestore::unset("AIPERF_DATASET_ACCEPT_ENCODING");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let inner = b"still-br-encoded";
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(inner).unwrap();
        let wire = encoder.finish().unwrap();

        let origin = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = origin.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = origin.accept().await.unwrap();
            let mut request = [0; 4096];
            let _ = stream.read(&mut request).await.unwrap();
            let mut response = format!(
                "HTTP/1.1 200 OK\r\nContent-Encoding: br\r\nContent-Encoding: gzip\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                wire.len()
            )
            .into_bytes();
            response.extend_from_slice(&wire);
            stream.write_all(&response).await.unwrap();
        });
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let bytes = fetcher
            .fetch(&format!("http://{address}/rows"), "repeated-coding", None)
            .await
            .expect("the last duplicate is gzip, so the gate accepts it");
        assert_eq!(
            &bytes[..],
            inner.as_slice(),
            "one gzip layer is inflated and the still-br remainder is cached"
        );
        server.await.unwrap();
    });
}

/// The dataset transport must carry the oracle's remote-dataset session
/// deadlines (`src/aiperf/dataset/remote/http_fetch.py:46` at `a56e9873`:
/// `ClientTimeout(total=None, sock_connect=30, sock_read=300)`).
///
/// This pins only the *values* returned by `dataset_client_config()`. It would
/// **not** notice a call site reverting to `ClientConfig::default()`, because it
/// never runs the fetch. The two call sites are pinned separately, by driving
/// each real resolver against a server that never answers —
/// `a_stalled_origin_fails_at_the_read_deadline_through_the_input_file_resolver`
/// and `..._through_the_public_dataset_resolver`. The transport-side proof that
/// `response_head_timeout_ns` actually bounds the head lives in
/// the `transport_http_wire` integration suite's `response_head_timeout` test.
/// All three are needed: this one pins the values, the two resolver tests pin
/// the wiring, and the transport test pins the mechanism.
#[test]
fn dataset_transport_carries_the_oracle_session_deadlines() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_transport_carries_the_oracle_session_deadlines"
        ),
        &[],
    ) {
        return;
    }
    // The defaults are only observable with no override in force. This body
    // runs alone in its own child process, so the unsets isolate it from an
    // ambient developer environment without touching the shared test-binary
    // environment the other tests read.
    let _read = aiperf_test_support::env_guard::EnvVarRestore::unset(
        aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_ENV,
    );
    let _connect = aiperf_test_support::env_guard::EnvVarRestore::unset(
        aiperf_workloads::dataset::fetch::DATASET_CONNECT_TIMEOUT_ENV,
    );
    let config = aiperf_workloads::dataset::fetch::dataset_client_config().expect("defaults parse");

    assert_eq!(
        config.connect_timeout_ns,
        Some(aiperf_workloads::dataset::fetch::DATASET_CONNECT_TIMEOUT_NS),
        "sock_connect=30 in the oracle's open_session"
    );
    assert_eq!(
        config.connect_timeout_ns,
        Some(30_000_000_000),
        "the oracle's sock_connect is 30 seconds"
    );
    // aiohttp arms `sock_read` on the connection protocol, so it covers the
    // response head and every body chunk. The native transport needs both knobs.
    assert_eq!(
        config.response_head_timeout_ns,
        Some(aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_NS),
        "sock_read must cover the response head, which connect_timeout does not"
    );
    assert_eq!(
        config.read_idle_timeout_ns,
        Some(aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_NS),
        "sock_read must cover the gap between body chunks"
    );
    assert_eq!(
        config.read_idle_timeout_ns,
        Some(300_000_000_000),
        "the oracle's sock_read is 300 seconds"
    );
    // Deliberately stricter than the oracle's `total=None`: the six-hour total is
    // a bound this port already has, and it backstops anything the per-read
    // deadlines miss (for example a body trickled one chunk every 299 s).
    assert_eq!(
        config.total_timeout_ns,
        Some(21_600_000_000_000),
        "the shared six-hour total is retained, not dropped"
    );
}

/// Accept one TCP connection, read the request, and never write a response
/// byte — the shape a hung forward proxy or a half-open load balancer produces.
///
/// Returns the bound address and a `JoinHandle` the caller aborts.
fn spawn_stalled_origin() -> (std::net::SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    // `std::net::TcpListener::bind` leaves the socket in blocking mode, and
    // `tokio::net::TcpListener::from_std` panics on a blocking fd ("Registering
    // a blocking socket with the tokio runtime is unsupported"). Switch it to
    // non-blocking before handing it to the runtime.
    listener.set_nonblocking(true).unwrap();
    let handle = tokio::spawn(async move {
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let (mut stream, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 4096];
        let _ = tokio::io::AsyncReadExt::read(&mut stream, &mut request).await;
        // Hold the socket open without answering.
        std::future::pending::<()>().await;
        drop(stream);
    });
    (address, handle)
}

/// Outer guard: without the read deadline the fetch never returns, so the
/// failure has to be observable from outside it.
const RESOLVER_GUARD: Duration = Duration::from_secs(12);

/// Ambient dataset settings that can preempt the diagnostic a timeout test
/// asserts, neutralized before the first configuration read or fetcher
/// construction.
///
/// Every caller runs alone in an isolated child process: a lock would only
/// serialize the tests that take it, while every other test in this binary
/// reads these variables unlocked. The guards still restore the original
/// values on drop, including during unwind.
struct DatasetTimeoutEnv {
    _connect: aiperf_test_support::env_guard::EnvVarRestore,
    _read: aiperf_test_support::env_guard::EnvVarRestore,
    _accept_encoding: aiperf_test_support::env_guard::EnvVarRestore,
    _remote_offline: aiperf_test_support::env_guard::EnvVarRestore,
    _hf_hub_offline: aiperf_test_support::env_guard::EnvVarRestore,
}

/// Neutralize every ambient setting that can preempt these timeout tests.
///
/// `connect` and `read` are the override values the test wants in force; `None`
/// clears the variable so the compiled-in default applies. The remaining
/// settings are always cleared: an invalid `AIPERF_DATASET_ACCEPT_ENCODING`
/// fails the fetcher before its deadline, and a truthy
/// `AIPERF_DATASET_REMOTE_OFFLINE` or `HF_HUB_OFFLINE` routes the
/// public-dataset reference to a cache-miss refusal before the network attempt.
fn isolate_dataset_timeout_env(connect: Option<&str>, read: Option<&str>) -> DatasetTimeoutEnv {
    assert!(
        aiperf_test_support::isolation::in_isolated_child(),
        "dataset timeout overrides are process-global; set them only in an isolated child"
    );
    let guard = |value: Option<&str>, key: &'static str| match value {
        Some(value) => aiperf_test_support::env_guard::EnvVarRestore::set(key, value),
        None => aiperf_test_support::env_guard::EnvVarRestore::unset(key),
    };
    DatasetTimeoutEnv {
        _connect: guard(
            connect,
            aiperf_workloads::dataset::fetch::DATASET_CONNECT_TIMEOUT_ENV,
        ),
        _read: guard(
            read,
            aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_ENV,
        ),
        _accept_encoding: aiperf_test_support::env_guard::EnvVarRestore::unset(
            "AIPERF_DATASET_ACCEPT_ENCODING",
        ),
        _remote_offline: aiperf_test_support::env_guard::EnvVarRestore::unset(
            "AIPERF_DATASET_REMOTE_OFFLINE",
        ),
        _hf_hub_offline: aiperf_test_support::env_guard::EnvVarRestore::unset("HF_HUB_OFFLINE"),
    }
}

/// The isolation helper must clear every ambient setting that can preempt the
/// diagnostic these tests assert, not only the two overrides they set.
#[test]
fn dataset_timeout_isolation_clears_every_relevant_ambient_setting() {
    // `HF_HUB_OFFLINE` is read by `resolve_input_file` in the remote-dataset
    // tests of this same binary, so this seeding must happen only in a child.
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::dataset_timeout_isolation_clears_every_relevant_ambient_setting"
        ),
        &[],
    ) {
        return;
    }
    // Seed every setting the helper must neutralize, so a dropped entry is
    // observable rather than silently inherited from the developer shell.
    let _seed = [
        aiperf_test_support::env_guard::EnvVarRestore::set(
            aiperf_workloads::dataset::fetch::DATASET_CONNECT_TIMEOUT_ENV,
            "bad-connect",
        ),
        aiperf_test_support::env_guard::EnvVarRestore::set(
            aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_ENV,
            "bad-read",
        ),
        aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_DATASET_ACCEPT_ENCODING", "br"),
        aiperf_test_support::env_guard::EnvVarRestore::set("AIPERF_DATASET_REMOTE_OFFLINE", "1"),
        aiperf_test_support::env_guard::EnvVarRestore::set("HF_HUB_OFFLINE", "1"),
    ];
    {
        let _env = isolate_dataset_timeout_env(Some("7"), None);
        assert_eq!(
            std::env::var_os(aiperf_workloads::dataset::fetch::DATASET_CONNECT_TIMEOUT_ENV),
            Some(std::ffi::OsString::from("7"))
        );
        assert_eq!(
            std::env::var_os(aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_ENV),
            None
        );
        for key in [
            "AIPERF_DATASET_ACCEPT_ENCODING",
            "AIPERF_DATASET_REMOTE_OFFLINE",
            "HF_HUB_OFFLINE",
        ] {
            assert_eq!(std::env::var_os(key), None, "{key} must be neutralized");
        }
    }
}

/// Site 1 — `aiperf_workloads::dataset::fetch`'s `HttpDatasetFetcher`.
///
/// Reverting that call site to `ClientConfig::default()` makes this hang until
/// the guard fires, so the wiring is genuinely pinned rather than assumed.
#[test]
fn a_stalled_origin_fails_at_the_read_deadline_through_the_input_file_resolver() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_stalled_origin_fails_at_the_read_deadline_through_the_input_file_resolver"
        ),
        &[],
    ) {
        return;
    }
    let _env = isolate_dataset_timeout_env(Some("1"), Some("1"));
    let _netrc = aiperf_test_support::env_guard::EnvVarRestore::set("NETRC", "");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let (address, server) = spawn_stalled_origin();
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let url = format!("http://{address}/dataset.jsonl");
        let outcome =
            tokio::time::timeout(RESOLVER_GUARD, fetcher.fetch_uncached(&url, None, None))
                .await
                .expect("the dataset read deadline must fire; without it this fetch never returns");
        server.abort();
        let error = outcome.expect_err("a stalled origin must not yield bytes");
        assert_eq!(
            error.to_string(),
            "invalid dataset: failed to download dataset: TimeoutError: \
             response head timeout after 1000000000ns; caused by: CancelledError()"
        );
    });
}

/// An invalid override is an error naming the variable, not a silent fallback
/// to the default — the media downloader's contract, mirrored.
#[test]
fn an_invalid_dataset_timeout_override_fails_closed() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::an_invalid_dataset_timeout_override_fails_closed"
        ),
        &[],
    ) {
        return;
    }
    // Neutralize the connect override and the coding before the first
    // configuration read: an ambient invalid connect value would otherwise be
    // parsed first and preempt the read-override diagnostic asserted below.
    let _env = isolate_dataset_timeout_env(None, Some("fast"));
    let message = aiperf_workloads::dataset::fetch::dataset_client_config()
        .expect_err("an unparseable override must fail closed");
    assert!(
        message.contains(aiperf_workloads::dataset::fetch::DATASET_READ_TIMEOUT_ENV),
        "the rejection must name the variable: {message}"
    );
    assert!(
        message.contains("off"),
        "the rejection must name the disable spelling: {message}"
    );
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        for _ in 0..2 {
            let error = fetcher
                .fetch_uncached("http://127.0.0.1:1/dataset.jsonl", None, None)
                .await
                .expect_err("invalid configuration must reject every download before I/O");
            assert_eq!(error.to_string(), format!("invalid dataset: {message}"));
        }
    });
}

/// `off` removes the deadline rather than being treated as an invalid value.
#[test]
fn the_dataset_timeout_override_can_be_disabled() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::the_dataset_timeout_override_can_be_disabled"
        ),
        &[],
    ) {
        return;
    }
    // Clear the connect override before the first config read so the asserted
    // default is the compiled-in one, not a developer-shell value.
    let _env = isolate_dataset_timeout_env(None, Some("off"));
    let config = aiperf_workloads::dataset::fetch::dataset_client_config().expect("off is valid");
    assert_eq!(config.response_head_timeout_ns, None);
    assert_eq!(config.read_idle_timeout_ns, None);
    assert_eq!(
        config.connect_timeout_ns,
        Some(30_000_000_000),
        "the other override keeps its default"
    );
}
