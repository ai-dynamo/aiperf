// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end resolution of an `https://` trace reference against a loopback
//! server: the reference materializes to a local file the loaders can read, a
//! sidecar manifest supplies the format, and a declared digest is enforced.

use std::io::Read;
use std::io::Write;
use std::net::TcpListener;
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

use aiperf_workloads::dataset::remote::RemoteErrorKind;
use aiperf_workloads::dataset::remote::ResolveConstraints;
use aiperf_workloads::dataset::remote::resolve_input_file;
use aiperf_workloads::dataset::remote::resolve_input_file_with_constraints;

const TRACE: &str = concat!(
    "{\"timestamp\": 0, \"input_length\": 1200, \"output_length\": 52, \"hash_ids\": [0, 1, 2]}\n",
    "{\"timestamp\": 105, \"input_length\": 1800, \"output_length\": 26, \"hash_ids\": [0, 3]}\n",
);

/// A different trace the server can start serving after a "publish".
const CHANGED_TRACE: &str =
    "{\"timestamp\": 0, \"input_length\": 999, \"output_length\": 11, \"hash_ids\": [9, 9, 9]}\n";

#[cfg(unix)]
fn trusted_temp_root() -> std::path::PathBuf {
    let root = std::env::var_os("AIPERF_TEST_TEMP_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/tmp"));
    std::fs::canonicalize(root).unwrap()
}

fn trusted_tempdir() -> tempfile::TempDir {
    #[cfg(unix)]
    {
        tempfile::tempdir_in(trusted_temp_root()).unwrap()
    }
    #[cfg(not(unix))]
    {
        tempfile::tempdir().unwrap()
    }
}

/// One route the loopback server answers.
#[derive(Clone)]
struct Route {
    path: &'static str,
    status: u16,
    body: String,
    /// The `ETag` the route advertises, and the exact `If-None-Match` value
    /// that revalidates it.
    etag: Option<&'static str>,
    /// Optional declared length used by refusal-before-body controls.
    declared_length: Option<u64>,
    /// Optional redirect target for credential-topology controls.
    location: Option<String>,
    last_modified: Option<&'static str>,
    omit_content_length: bool,
}

impl Route {
    fn new(path: &'static str, status: u16, body: String) -> Self {
        Self {
            path,
            status,
            body,
            etag: None,
            declared_length: None,
            location: None,
            last_modified: None,
            omit_content_length: false,
        }
    }

    fn with_etag(path: &'static str, status: u16, body: String, etag: &'static str) -> Self {
        Self {
            path,
            status,
            body,
            etag: Some(etag),
            declared_length: None,
            location: None,
            last_modified: None,
            omit_content_length: false,
        }
    }

    fn with_declared_length(mut self, length: u64) -> Self {
        self.declared_length = Some(length);
        self
    }

    fn with_location(mut self, location: String) -> Self {
        self.location = Some(location);
        self
    }

    fn with_last_modified(mut self, value: &'static str) -> Self {
        self.last_modified = Some(value);
        self
    }

    fn without_content_length(mut self) -> Self {
        self.omit_content_length = true;
        self
    }
}

/// A loopback HTTP server answering a mutable route table until it is stopped.
struct Server {
    base_url: String,
    stop: Arc<AtomicBool>,
    routes: Arc<Mutex<Vec<Route>>>,
    /// Ordered responses for one path; the final response remains in effect.
    scripted: Arc<Mutex<Vec<Route>>>,
    /// Every request the server accepted.
    requests: Arc<AtomicUsize>,
    /// Every `304 Not Modified` the server answered.
    not_modified: Arc<AtomicUsize>,
    /// Method, path, and Authorization header for every accepted request.
    observations: Arc<Mutex<Vec<(String, String, String)>>>,
}

impl Server {
    fn start(routes: Vec<Route>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let address = listener.local_addr().expect("local address");
        let stop = Arc::new(AtomicBool::new(false));
        let routes = Arc::new(Mutex::new(routes));
        let scripted = Arc::new(Mutex::new(Vec::new()));
        let requests = Arc::new(AtomicUsize::new(0));
        let not_modified = Arc::new(AtomicUsize::new(0));
        let observations = Arc::new(Mutex::new(Vec::new()));
        let stopping = Arc::clone(&stop);
        let served_routes = Arc::clone(&routes);
        let served_scripted = Arc::clone(&scripted);
        let request_count = Arc::clone(&requests);
        let not_modified_count = Arc::clone(&not_modified);
        let served_observations = Arc::clone(&observations);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stopping.load(Ordering::Relaxed) {
                    return;
                }
                let Ok(stream) = stream else { continue };
                serve(
                    stream,
                    &served_routes,
                    &served_scripted,
                    &request_count,
                    &not_modified_count,
                    &served_observations,
                );
            }
        });
        Self {
            base_url: format!("http://{address}"),
            stop,
            routes,
            scripted,
            requests,
            not_modified,
            observations,
        }
    }

    fn start_scripted(routes: Vec<Route>) -> Self {
        let server = Self::start(Vec::new());
        *server.scripted.lock().unwrap() = routes;
        server
    }

    /// Replace (or add) one route, as a publisher replacing an object would.
    fn set_route(&self, route: Route) {
        let mut routes = self.routes.lock().unwrap();
        match routes
            .iter_mut()
            .find(|existing| existing.path == route.path)
        {
            Some(existing) => *existing = route,
            None => routes.push(route),
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn serve(
    mut stream: TcpStream,
    routes: &Mutex<Vec<Route>>,
    scripted: &Mutex<Vec<Route>>,
    requests: &AtomicUsize,
    not_modified: &AtomicUsize,
    observations: &Mutex<Vec<(String, String, String)>>,
) {
    let mut buffer = [0_u8; 4096];
    let read = stream.read(&mut buffer).unwrap_or(0);
    let request = String::from_utf8_lossy(&buffer[..read]);
    requests.fetch_add(1, Ordering::Relaxed);
    let method = request
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().next())
        .unwrap_or("GET")
        .to_owned();
    let path = request
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_owned();
    let authorization = request
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("authorization")
                .then(|| value.trim().to_owned())
        })
        .unwrap_or_default();
    observations
        .lock()
        .unwrap()
        .push((method.clone(), path.clone(), authorization));
    let if_none_match = request.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case("if-none-match")
            .then(|| value.trim().to_owned())
    });
    let scripted_route = {
        let mut scripted = scripted.lock().unwrap();
        if scripted
            .first()
            .is_some_and(|route| route.path == path.as_str())
        {
            let route = scripted.first().cloned();
            if scripted.len() > 1 {
                scripted.remove(0);
            }
            route
        } else {
            None
        }
    };
    let route = scripted_route.or_else(|| {
        routes
            .lock()
            .unwrap()
            .iter()
            .find(|route| route.path == path.as_str())
            .cloned()
    });
    let response = match route {
        Some(route) if route.location.is_some() => {
            let location = route.location.unwrap_or_default();
            format!(
                "HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
        }
        // A matching validator revalidates the cached representation.
        Some(route) if route.etag.is_some() && if_none_match.as_deref() == route.etag => {
            not_modified.fetch_add(1, Ordering::Relaxed);
            format!(
                "HTTP/1.1 304 Not Modified\r\nETag: {}\r\nConnection: close\r\n\r\n",
                route.etag.unwrap_or_default()
            )
        }
        Some(route) => {
            let mut response = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\n",
                status = route.status,
                reason = if route.status == 200 {
                    "OK"
                } else {
                    "Not Found"
                },
            );
            if !route.omit_content_length {
                response.push_str(&format!(
                    "Content-Length: {}\r\n",
                    route.declared_length.unwrap_or(route.body.len() as u64)
                ));
            }
            if let Some(etag) = route.etag {
                response.push_str(&format!("ETag: {etag}\r\n"));
            }
            if let Some(last_modified) = route.last_modified {
                response.push_str(&format!("Last-Modified: {last_modified}\r\n"));
            }
            response.push_str("Connection: close\r\n\r\n");
            if method != "HEAD" {
                response.push_str(&route.body);
            }
            response
        }
        None => {
            let body = "not found";
            format!(
                "HTTP/1.1 404 Not Found\r\nContent-Length: {}\r\n\
                 Content-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
        }
    };
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    let digest = sha2::Sha256::digest(bytes);
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Run `test` alone in a fresh child process whose remote cache is a private
/// temporary directory, and return `true` in the parent once it passed.
///
/// The cache root reaches the child through its spawn environment, so no test
/// ever mutates this binary's shared process environment: concurrently running
/// tests here read `AIPERF_DATASET_*` overrides unlocked, and any in-process
/// write would race them. The parent owns the directory and removes it after
/// the child exits.
fn isolated_with_temporary_cache(test: &str) -> bool {
    if aiperf_test_support::isolation::is_isolated_child(test) {
        return false;
    }
    let directory = trusted_tempdir();
    let root = directory.path().join("cache");
    aiperf_test_support::isolation::ran_in_child(
        test,
        &[(
            "AIPERF_DATASET_REMOTE_CACHE_DIR",
            Some(root.to_str().expect("a UTF-8 temporary cache root")),
        )],
    )
}

#[tokio::test]
async fn an_https_reference_materializes_to_a_local_file_with_its_sidecar_format() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_https_reference_materializes_to_a_local_file_with_its_sidecar_format"
    )) {
        return;
    }
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
        sha256_hex(TRACE.as_bytes())
    );
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let resolved = resolve_input_file(&reference, None)
        .await
        .expect("the loopback trace resolves");
    assert_eq!(
        std::fs::read_to_string(&resolved.local_path).expect("the materialized file is readable"),
        TRACE
    );
    assert_eq!(resolved.format.as_deref(), Some("mooncake_trace"));
    assert_eq!(resolved.sha256, sha256_hex(TRACE.as_bytes()));
    assert!(resolved.pinned_ref.contains(&resolved.sha256));
}

#[tokio::test]
async fn planning_sniffs_timestamp_presence_before_materialization() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::planning_sniffs_timestamp_presence_before_materialization"
    )) {
        return;
    }
    for (body, expected) in [
        (TRACE, true),
        ("{\"input_length\": 1200, \"output_length\": 52}\n", false),
    ] {
        let server = Server::start(vec![Route::new("/trace.jsonl", 200, body.to_owned())]);
        let reference = format!("{}/trace.jsonl", server.base_url);
        let resolved = resolve_input_file_with_constraints(
            &reference,
            Some("mooncake_trace"),
            ResolveConstraints {
                sniff_first_record_timestamp: true,
                ..ResolveConstraints::default()
            },
        )
        .await
        .expect("the planning probe resolves");
        assert_eq!(resolved.prefix_first_record_has_timestamp, Some(expected));
        // HEAD, sidecar access, the bounded prefix, and full materialization.
        assert_eq!(server.requests.load(Ordering::Relaxed), 4);
    }
}

#[tokio::test]
async fn versioned_access_and_prefix_keep_the_pinned_timestamp_verdict() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::versioned_access_and_prefix_keep_the_pinned_timestamp_verdict"
    )) {
        return;
    }
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let resolved = resolve_input_file_with_constraints(
        &reference,
        Some("mooncake_trace"),
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("agreeing versioned access and prefix retain their timestamp verdict");
    assert_eq!(resolved.prefix_first_record_has_timestamp, Some(true));
}

#[tokio::test]
async fn unversioned_access_and_prefix_use_the_materialized_timestamp_verdict() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::unversioned_access_and_prefix_use_the_materialized_timestamp_verdict"
    )) {
        return;
    }
    let timestamped = TRACE;
    let untimestamped = "{\"input_length\":64,\"output_length\":1}\n";
    let server = Server::start_scripted(vec![
        Route::new("/trace.jsonl", 200, timestamped.to_owned()),
        Route::new("/trace.jsonl", 200, timestamped.to_owned()),
        Route::new("/trace.jsonl", 200, untimestamped.to_owned()),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let resolved = resolve_input_file_with_constraints(
        &reference,
        Some("mooncake_trace"),
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("unversioned access and prefix defer to the materialized first record");
    assert_eq!(resolved.prefix_first_record_has_timestamp, Some(false));
    assert_eq!(
        std::fs::read_to_string(resolved.local_path).unwrap(),
        untimestamped
    );
}

#[tokio::test]
async fn planning_rejects_a_version_change_on_the_final_get_only() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::planning_rejects_a_version_change_on_the_final_get_only"
    )) {
        return;
    }
    let server = Server::start_scripted(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl", 200, CHANGED_TRACE.to_owned(), "\"v2\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file_with_constraints(
        &reference,
        Some("mooncake_trace"),
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
    assert!(error.what.contains("changed after its version was pinned"));
    assert_eq!(server.requests.load(Ordering::Relaxed), 4);
}

#[tokio::test]
async fn planning_rejects_a_version_change_between_head_and_prefix() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::planning_rejects_a_version_change_between_head_and_prefix"
    )) {
        return;
    }
    let server = Server::start_scripted(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl", 200, CHANGED_TRACE.to_owned(), "\"v2\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file_with_constraints(
        &reference,
        Some("mooncake_trace"),
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
    assert!(error.what.contains("changed after its version was pinned"));
    assert_eq!(server.requests.load(Ordering::Relaxed), 3);
}

#[tokio::test]
async fn last_modified_without_a_head_length_still_binds_the_prefix_date() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::last_modified_without_a_head_length_still_binds_the_prefix_date"
    )) {
        return;
    }
    let server = Server::start_scripted(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified("Wed, 21 Oct 2015 07:28:00 GMT")
            .without_content_length(),
        Route::new("/trace.jsonl", 200, CHANGED_TRACE.to_owned())
            .with_last_modified("Wed, 21 Oct 2015 07:29:00 GMT"),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file_with_constraints(
        &reference,
        Some("mooncake_trace"),
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
    assert!(error.what.contains("changed after its version was pinned"));
    assert_eq!(server.requests.load(Ordering::Relaxed), 3);
}

#[tokio::test]
async fn cached_last_modified_with_length_still_downloads_when_head_omits_length() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::cached_last_modified_with_length_still_downloads_when_head_omits_length"
    )) {
        return;
    }
    let server = Server::start_scripted(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified("Wed, 21 Oct 2015 07:28:00 GMT"),
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified("Wed, 21 Oct 2015 07:28:00 GMT"),
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified("Wed, 21 Oct 2015 07:28:00 GMT")
            .without_content_length(),
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified("Wed, 21 Oct 2015 07:28:00 GMT")
            .without_content_length(),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    resolve_input_file(&reference, Some("mooncake_trace"))
        .await
        .unwrap();
    assert_eq!(server.requests.load(Ordering::Relaxed), 3);
    let resolved = resolve_input_file(&reference, Some("mooncake_trace"))
        .await
        .unwrap();
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
    assert_eq!(
        server.requests.load(Ordering::Relaxed),
        6,
        "the second resolution must include its full data GET"
    );
}

#[tokio::test]
async fn an_unversioned_prefix_defers_the_timestamp_verdict_to_materialization() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_unversioned_prefix_defers_the_timestamp_verdict_to_materialization"
    )) {
        return;
    }
    let server = Server::start_scripted(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let resolved = resolve_input_file_with_constraints(
        &reference,
        Some("mooncake_trace"),
        ResolveConstraints {
            sniff_first_record_timestamp: true,
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(resolved.prefix_first_record_has_timestamp, None);
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
    assert_eq!(server.requests.load(Ordering::Relaxed), 4);
}

#[tokio::test]
async fn a_declared_digest_that_does_not_match_the_bytes_fails_closed() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_declared_digest_that_does_not_match_the_bytes_fails_closed"
    )) {
        return;
    }
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
        "0".repeat(64)
    );
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file(&reference, None)
        .await
        .expect_err("a digest mismatch must fail");
    assert_eq!(error.kind, RemoteErrorKind::ChecksumMismatch);
}

#[tokio::test]
async fn an_oversized_sidecar_fails_as_a_manifest_before_data_download() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_oversized_sidecar_fails_as_a_manifest_before_data_download"
    )) {
        return;
    }
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, "{}".to_owned())
            .with_declared_length(1024 * 1024 + 1),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file(&reference, None)
        .await
        .expect_err("an oversized sidecar must be refused");
    assert_eq!(error.kind, RemoteErrorKind::ManifestInvalid);
    assert!(error.what.contains("1 MiB"), "{error}");
    assert_eq!(server.requests.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn an_authored_format_that_disagrees_with_the_manifest_fails_before_download() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_authored_format_that_disagrees_with_the_manifest_fails_before_download"
    )) {
        return;
    }
    let sidecar = "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}".to_owned();
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file(&reference, Some("single_turn"))
        .await
        .expect_err("a format disagreement must fail");
    assert_eq!(error.kind, RemoteErrorKind::Incompatible);
    assert_eq!(server.requests.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn endpoint_incompatibility_fails_before_the_data_download() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::endpoint_incompatibility_fails_before_the_data_download"
    )) {
        return;
    }
    let sidecar = "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"requires\":{\"endpoint_types\":[\"embeddings\"]}}".to_owned();
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            endpoint_type: Some("chat_completions"),
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::Incompatible);
    assert_eq!(server.requests.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn aiperf_version_incompatibility_fails_before_the_data_download() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::aiperf_version_incompatibility_fails_before_the_data_download"
    )) {
        return;
    }
    let sidecar = "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"requires\":{\"aiperf\":\">=999.0\"}}".to_owned();
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            endpoint_type: Some("chat_completions"),
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::Incompatible);
    assert_eq!(server.requests.load(Ordering::Relaxed), 2);
}

#[tokio::test]
async fn a_compatible_manifest_proceeds_to_the_data_download() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_compatible_manifest_proceeds_to_the_data_download"
    )) {
        return;
    }
    let sidecar = "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"requires\":{\"endpoint_types\":[\"chat_completions\"]}}".to_owned();
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let resolved = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            endpoint_type: Some("chat_completions"),
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
    assert_eq!(server.requests.load(Ordering::Relaxed), 3);
}

/// Format validation wins over cache materialization, even when the cache
/// entry's directory is occupied by a regular file.
#[tokio::test]
async fn a_format_disagreement_precedes_an_unusable_cache_error() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_format_disagreement_precedes_an_unusable_cache_error"
    )) {
        return;
    }
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new(
            "/trace.jsonl.aiperf.json",
            200,
            "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}".to_owned(),
        ),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let key = aiperf_workloads::dataset::remote::RemoteRef::parse(&reference)
        .unwrap()
        .canonical();
    let root =
        std::path::PathBuf::from(std::env::var_os("AIPERF_DATASET_REMOTE_CACHE_DIR").unwrap());
    std::fs::create_dir_all(&root).unwrap();
    let blocked = root.join(sha256_hex(key.as_bytes()));
    std::fs::write(&blocked, b"not a directory").unwrap();
    let error = resolve_input_file(&reference, Some("single_turn"))
        .await
        .expect_err("format disagreement must precede a cache write");
    assert_eq!(error.kind, RemoteErrorKind::Incompatible, "{error:?}");
    assert!(
        error.what.contains("declares format 'mooncake_trace'"),
        "{error}"
    );
    assert_eq!(server.requests.load(Ordering::Relaxed), 2);
    assert_eq!(std::fs::read(&blocked).unwrap(), b"not a directory");
    std::fs::remove_file(blocked).unwrap();
}

/// Exercise the public resolver: unsafe metadata must cause an unconditional
/// fetch, not a conditional cache hit or a fatal cache-read error.
async fn assert_unsafe_metadata_is_a_miss(tamper: impl FnOnce(&std::path::Path)) {
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    let metadata = cold.local_path.parent().unwrap().join("entry.json");
    tamper(&metadata);
    let warm = resolve_input_file(&reference, None)
        .await
        .expect("unsafe metadata is a cache miss, not an error");
    assert_eq!(std::fs::read_to_string(warm.local_path).unwrap(), TRACE);
    assert_eq!(server.not_modified.load(Ordering::Relaxed), 0);
    assert!(std::fs::symlink_metadata(metadata).unwrap().is_file());
}

#[tokio::test]
async fn oversized_cache_metadata_is_a_miss() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::oversized_cache_metadata_is_a_miss"
    )) {
        return;
    }
    assert_unsafe_metadata_is_a_miss(|path| {
        let mut bytes = std::fs::read(path).unwrap();
        // Keep valid metadata, padded beyond the ceiling: the unbounded reader
        // would accept it and send its validator.
        bytes.resize(1024 * 1024 + 1, b' ');
        std::fs::write(path, bytes).unwrap();
    })
    .await;
}

#[cfg(unix)]
#[tokio::test]
async fn symlinked_cache_metadata_is_a_miss() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::symlinked_cache_metadata_is_a_miss"
    )) {
        return;
    }
    assert_unsafe_metadata_is_a_miss(|path| {
        let target = path.with_file_name("metadata-target.json");
        std::fs::rename(path, &target).unwrap();
        std::os::unix::fs::symlink(target, path).unwrap();
    })
    .await;
}

#[cfg(unix)]
#[tokio::test]
async fn fifo_cache_metadata_is_a_miss() {
    use std::os::unix::ffi::OsStrExt;

    if isolated_with_temporary_cache(concat!(module_path!(), "::fifo_cache_metadata_is_a_miss")) {
        return;
    }

    assert_unsafe_metadata_is_a_miss(|path| {
        std::fs::remove_file(path).unwrap();
        let name = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: name is a live, NUL-terminated path; mkfifo retains no pointer.
        assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
    })
    .await;
}

#[tokio::test]
async fn a_missing_object_is_reported_as_not_found() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_missing_object_is_reported_as_not_found"
    )) {
        return;
    }
    let server = Server::start(vec![]);
    let reference = format!("{}/absent.jsonl", server.base_url);
    let error = resolve_input_file(&reference, None)
        .await
        .expect_err("a missing object must fail");
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
}

/// A warm resolve revalidates both objects and serves the cached bytes when the
/// origin answers `304 Not Modified`: no body is transferred and the materialized
/// file is unchanged.
#[tokio::test]
async fn a_validated_fresh_cache_hit_skips_the_data_request() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_validated_fresh_cache_hit_skips_the_data_request"
    )) {
        return;
    }
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
        sha256_hex(TRACE.as_bytes())
    );
    let server = Server::start(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl.aiperf.json", 200, sidecar, "\"sidecar-v1\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None)
        .await
        .expect("the cold resolve downloads");
    let requests_after_cold = server.requests.load(Ordering::Relaxed);
    let warm = resolve_input_file(&reference, None)
        .await
        .expect("the warm resolve revalidates");
    assert_eq!(
        warm.local_path, cold.local_path,
        "a validated hit serves the same cached file"
    );
    assert_eq!(
        std::fs::read_to_string(&warm.local_path).expect("the cached file is readable"),
        TRACE
    );
    assert_eq!(warm.sha256, sha256_hex(TRACE.as_bytes()));
    assert_eq!(warm.format.as_deref(), Some("mooncake_trace"));
    assert_eq!(
        server.not_modified.load(Ordering::Relaxed),
        1,
        "only the sidecar needs conditional revalidation"
    );
    assert_eq!(
        server.requests.load(Ordering::Relaxed) - requests_after_cold,
        2,
        "a warm resolve makes HEAD and a conditional sidecar request, with no data request"
    );
}

/// An origin that sends no validator leaves the entry unversioned, so a repeat
/// resolve downloads both objects again rather than trusting the cache.
#[tokio::test]
async fn an_unversioned_entry_is_downloaded_again() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_unversioned_entry_is_downloaded_again"
    )) {
        return;
    }
    let sidecar = "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}".to_owned();
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()),
        Route::new("/trace.jsonl.aiperf.json", 200, sidecar),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    resolve_input_file(&reference, None)
        .await
        .expect("the cold resolve downloads");
    let requests_after_cold = server.requests.load(Ordering::Relaxed);
    resolve_input_file(&reference, None)
        .await
        .expect("the repeat resolve downloads again");
    assert_eq!(
        server.not_modified.load(Ordering::Relaxed),
        0,
        "an unversioned entry cannot be revalidated"
    );
    assert_eq!(
        server.requests.load(Ordering::Relaxed) - requests_after_cold,
        3,
        "an unversioned entry must repeat HEAD and re-download the sidecar and data"
    );
}

/// A validator that no longer matches re-downloads the object: the cached bytes
/// are not served just because a validator was recorded once.
#[tokio::test]
async fn a_changed_object_is_downloaded_again() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_changed_object_is_downloaded_again"
    )) {
        return;
    }
    let sidecar = "{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\"}".to_owned();
    let server = Server::start(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl.aiperf.json", 200, sidecar, "\"sidecar-v1\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None)
        .await
        .expect("the cold resolve downloads");
    // The publisher replaced the object at the same path with a new ETag.
    server.set_route(Route::with_etag(
        "/trace.jsonl",
        200,
        CHANGED_TRACE.to_owned(),
        "\"v2\"",
    ));
    let refreshed = resolve_input_file(&reference, None)
        .await
        .expect("the changed object downloads again");
    assert_ne!(cold.sha256, refreshed.sha256);
    assert_eq!(
        std::fs::read_to_string(&refreshed.local_path).expect("the new file is readable"),
        CHANGED_TRACE
    );
    assert_eq!(refreshed.sha256, sha256_hex(CHANGED_TRACE.as_bytes()));
}

#[tokio::test]
async fn an_access_stage_version_pin_refuses_changed_bytes() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_access_stage_version_pin_refuses_changed_bytes"
    )) {
        return;
    }
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    server.set_route(Route::with_etag(
        "/trace.jsonl",
        200,
        CHANGED_TRACE.to_owned(),
        "\"v2\"",
    ));
    let error = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&cold.resolved_version),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect_err("the second stage must not accept a version selected after access");
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
    assert!(error.what.contains("changed after its version was pinned"));

    server.set_route(Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    ));
    let restored = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&cold.resolved_version),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("the refused replacement must not evict the access-stage bytes");
    assert_eq!(std::fs::read_to_string(restored.local_path).unwrap(), TRACE);
}

#[tokio::test]
async fn an_unversioned_access_stage_digest_refuses_changed_bytes() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_unversioned_access_stage_digest_refuses_changed_bytes"
    )) {
        return;
    }
    let server = Server::start(vec![Route::new("/trace.jsonl", 200, TRACE.to_owned())]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(cold.resolved_version, "unversioned");
    server.set_route(Route::new("/trace.jsonl", 200, CHANGED_TRACE.to_owned()));
    let error = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&cold.resolved_version),
            expected_sha256: Some(&cold.sha256),
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
    assert_eq!(std::fs::read_to_string(&cold.local_path).unwrap(), TRACE);

    server.set_route(Route::new("/trace.jsonl", 200, TRACE.to_owned()));
    let restored = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&cold.resolved_version),
            expected_sha256: Some(&cold.sha256),
            ..ResolveConstraints::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(std::fs::read_to_string(restored.local_path).unwrap(), TRACE);
}

#[tokio::test]
async fn an_unversioned_parent_digest_allows_last_modified_without_length() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_unversioned_parent_digest_allows_last_modified_without_length"
    )) {
        return;
    }
    let route = || {
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified("Wed, 11 Nov 2026 15:00:00 GMT")
            .without_content_length()
    };
    let server = Server::start(vec![route()]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let parent = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(parent.resolved_version, "unversioned");

    let execution = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&parent.resolved_version),
            expected_sha256: Some(&parent.sha256),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("Last-Modified without a length must not contradict the parent's unversioned pin");
    assert_eq!(execution.resolved_version, "unversioned");
    assert_eq!(execution.sha256, parent.sha256);
    assert_eq!(
        std::fs::read_to_string(execution.local_path).unwrap(),
        TRACE
    );
}

#[tokio::test]
async fn a_length_pinned_parent_allows_last_modified_without_get_length() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_length_pinned_parent_allows_last_modified_without_get_length"
    )) {
        return;
    }
    let last_modified = "Wed, 11 Nov 2026 15:00:00 GMT";
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()).with_last_modified(last_modified),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let parent = resolve_input_file(&reference, None).await.unwrap();
    assert!(parent.resolved_version.starts_with("lm:"));
    assert!(!parent.resolved_version.ends_with('|'));

    server.set_route(
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified(last_modified)
            .without_content_length(),
    );
    let execution = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&parent.resolved_version),
            expected_sha256: Some(&parent.sha256),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("an omitted GET length must remain compatible with the length-pinned parent");
    assert_eq!(execution.resolved_version, "unversioned");
    assert_eq!(execution.sha256, parent.sha256);
    assert_eq!(
        std::fs::read_to_string(execution.local_path).unwrap(),
        TRACE
    );
}

#[tokio::test]
async fn a_stale_execution_cache_is_refreshed_to_the_parent_pin() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_stale_execution_cache_is_refreshed_to_the_parent_pin"
    )) {
        return;
    }
    let root = trusted_tempdir();
    let stale_root = root.path().join("execution-cache");
    let parent_root = root.path().join("parent-cache");
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let stale = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            cache_root: Some(stale_root.as_path()),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("the execution cache starts on the old representation");
    assert_eq!(stale.resolved_version, "etag:\"v1\"");

    server.set_route(Route::with_etag(
        "/trace.jsonl",
        200,
        CHANGED_TRACE.to_owned(),
        "\"v2\"",
    ));
    let parent = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            cache_root: Some(parent_root.as_path()),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("the parent pins the replacement in its independent cache");
    assert_eq!(parent.resolved_version, "etag:\"v2\"");

    let execution = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&parent.resolved_version),
            expected_sha256: Some(&parent.sha256),
            cache_root: Some(stale_root.as_path()),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("a stale execution cache is a miss, not a sticky refusal of the parent's pin");
    assert_eq!(execution.resolved_version, parent.resolved_version);
    assert_eq!(execution.sha256, parent.sha256);
    assert!(execution.local_path.starts_with(&stale_root));
    assert_eq!(
        std::fs::read_to_string(execution.local_path).unwrap(),
        CHANGED_TRACE
    );
}

#[tokio::test]
async fn an_unversioned_parent_allows_last_modified_head_length_without_get_length() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::an_unversioned_parent_allows_last_modified_head_length_without_get_length"
    )) {
        return;
    }
    let last_modified = "Wed, 11 Nov 2026 15:00:00 GMT";
    let head =
        || Route::new("/trace.jsonl", 200, TRACE.to_owned()).with_last_modified(last_modified);
    let get = || {
        Route::new("/trace.jsonl", 200, TRACE.to_owned())
            .with_last_modified(last_modified)
            .without_content_length()
    };
    let server = Server::start_scripted(vec![head(), get(), head(), get()]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let parent = resolve_input_file(&reference, None)
        .await
        .expect("HEAD length does not become the parent's data validator");
    assert_eq!(parent.resolved_version, "unversioned");

    let execution = resolve_input_file_with_constraints(
        &reference,
        None,
        ResolveConstraints {
            expected_version: Some(&parent.resolved_version),
            expected_sha256: Some(&parent.sha256),
            ..ResolveConstraints::default()
        },
    )
    .await
    .expect("an unversioned parent delegates to GET identity plus its content digest");
    assert_eq!(execution.resolved_version, "unversioned");
    assert_eq!(execution.sha256, parent.sha256);
    assert_eq!(
        std::fs::read_to_string(execution.local_path).unwrap(),
        TRACE
    );
}

#[tokio::test]
async fn a_host_content_pin_refuses_changed_bytes_without_poisoning_the_cache() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_host_content_pin_refuses_changed_bytes_without_poisoning_the_cache"
    )) {
        return;
    }
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(cold.pinned_ref.matches("#sha256=").count(), 1);

    server.set_route(Route::with_etag(
        "/trace.jsonl",
        200,
        CHANGED_TRACE.to_owned(),
        "\"v2\"",
    ));
    let error = resolve_input_file(&cold.pinned_ref, None)
        .await
        .expect_err("the pinned reference must reject changed content");
    assert_eq!(error.kind, RemoteErrorKind::ChecksumMismatch);
    assert!(error.what.contains(&cold.sha256), "{error}");
    assert!(
        error.what.contains(&sha256_hex(CHANGED_TRACE.as_bytes())),
        "{error}"
    );

    server.set_route(Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    ));
    let restored = resolve_input_file(&cold.pinned_ref, None)
        .await
        .expect("the refused replacement must not evict the valid pinned bytes");
    assert_eq!(std::fs::read_to_string(restored.local_path).unwrap(), TRACE);
    assert_eq!(restored.pinned_ref, cold.pinned_ref);
}

#[tokio::test]
async fn sidecar_statuses_follow_absence_and_retry_contract() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::sidecar_statuses_follow_absence_and_retry_contract"
    )) {
        return;
    }
    for status in [401, 403, 404, 410] {
        let server = Server::start(vec![
            Route::new("/trace.jsonl", 200, TRACE.to_owned()),
            Route::new("/trace.jsonl.aiperf.json", status, String::new()),
        ]);
        let reference = format!("{}/trace.jsonl", server.base_url);
        let resolved = resolve_input_file(&reference, None)
            .await
            .expect("a documented absent sidecar still permits data access");
        assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
        assert_eq!(
            server.requests.load(Ordering::Relaxed),
            3,
            "HTTP {status} must allow HEAD, sidecar, and data access"
        );
    }
    for status in [400, 405, 409] {
        let server = Server::start(vec![
            Route::new("/trace.jsonl", 200, TRACE.to_owned()),
            Route::new("/trace.jsonl.aiperf.json", status, String::new()),
        ]);
        let reference = format!("{}/trace.jsonl", server.base_url);
        let resolved = resolve_input_file(&reference, None)
            .await
            .expect("any 4xx except 429 is an absent sidecar");
        assert!(resolved.manifest.is_none(), "HTTP {status}");
        assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
        assert_eq!(
            server.requests.load(Ordering::Relaxed),
            3,
            "HTTP {status} must allow HEAD, sidecar, and data access"
        );
    }
    for status in [429, 500] {
        let server = Server::start(vec![
            Route::new("/trace.jsonl", 200, TRACE.to_owned()),
            Route::new("/trace.jsonl.aiperf.json", status, String::new()),
        ]);
        let reference = format!("{}/trace.jsonl", server.base_url);
        let _error = resolve_input_file(&reference, None)
            .await
            .expect_err("throttling and server errors remain fatal");
        assert_eq!(
            server.requests.load(Ordering::Relaxed),
            6,
            "HTTP {status} must retry HEAD plus the sidecar without reaching the data GET"
        );
    }
}

/// A `304` is only a hit if the cached bytes still verify: a corrupted cache
/// file is re-downloaded instead of served.
#[tokio::test]
async fn a_corrupt_cached_file_is_downloaded_again() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::a_corrupt_cached_file_is_downloaded_again"
    )) {
        return;
    }
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
        sha256_hex(TRACE.as_bytes())
    );
    let server = Server::start(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl.aiperf.json", 200, sidecar, "\"sidecar-v1\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None)
        .await
        .expect("the cold resolve downloads");
    // Corrupt the cached bytes while keeping the metadata's validator.
    std::fs::write(&cold.local_path, b"corrupted").expect("corrupt the cache entry");
    let repaired = resolve_input_file(&reference, None)
        .await
        .expect("the corrupted cache is re-downloaded");
    assert_eq!(
        std::fs::read_to_string(&repaired.local_path).expect("the repaired file is readable"),
        TRACE
    );
}

#[cfg(unix)]
fn set_test_cache(root: &std::path::Path) {
    assert!(
        aiperf_test_support::isolation::in_isolated_child(),
        "the remote cache override is process-global; set it only in an isolated child"
    );
    // Resolve only system temp-path aliases. A deliberately symlinked cache
    // root must remain a link so the production refusal is what gets tested.
    let portable = if std::fs::symlink_metadata(root)
        .is_ok_and(|metadata| metadata.file_type().is_symlink())
    {
        root.to_owned()
    } else {
        let mut existing = root;
        let mut missing = Vec::new();
        while !existing.exists() {
            missing.push(existing.file_name().unwrap().to_owned());
            existing = existing.parent().unwrap();
        }
        let mut portable = std::fs::canonicalize(existing).unwrap();
        for component in missing.iter().rev() {
            portable.push(component);
        }
        portable
    };
    // SAFETY: every caller runs in its own isolated child process, so this
    // process-global cache override cannot race another test.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_CACHE_DIR", portable) };
}

#[cfg(unix)]
#[tokio::test]
async fn group_and_world_writable_roots_fail_before_any_network_access() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::group_and_world_writable_roots_fail_before_any_network_access"
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    for mode in [0o770, 0o777] {
        let temporary = trusted_tempdir();
        let root = temporary.path().join("cache");
        std::fs::create_dir(&root).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(mode)).unwrap();
        set_test_cache(&root);
        let server = Server::start(vec![Route::new("/trace.jsonl", 200, TRACE.to_owned())]);
        let reference = format!("{}/trace-{mode:o}.jsonl", server.base_url);
        let error = resolve_input_file(&reference, None).await.unwrap_err();
        assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
        assert!(
            error
                .to_string()
                .contains("AIPERF_DATASET_REMOTE_CACHE_DIR")
        );
        assert_eq!(server.requests.load(Ordering::Relaxed), 0);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn foreign_owned_and_non_directory_roots_fail_before_any_network_access() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::foreign_owned_and_non_directory_roots_fail_before_any_network_access"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    let foreign = temporary.path().join("foreign-cache");
    // SAFETY: a plain process attribute read with no preconditions.
    let root = if unsafe { libc::geteuid() } == 0 {
        std::fs::create_dir(&foreign).unwrap();
        std::os::unix::fs::chown(&foreign, Some(65534), Some(65534))
            .expect("hand the cache root to a different uid");
        foreign
    } else {
        // `/` is guaranteed to be a real directory owned by a different uid.
        std::path::PathBuf::from("/")
    };
    set_test_cache(&root);
    let server = Server::start(vec![Route::new("/trace.jsonl", 200, TRACE.to_owned())]);
    let error = resolve_input_file(&format!("{}/trace.jsonl", server.base_url), None)
        .await
        .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert!(
        error
            .to_string()
            .contains("AIPERF_DATASET_REMOTE_CACHE_DIR")
    );
    assert_eq!(server.requests.load(Ordering::Relaxed), 0);

    let file_root = temporary.path().join("not-a-directory");
    std::fs::write(&file_root, b"not a cache directory").unwrap();
    set_test_cache(&file_root);
    let error = resolve_input_file(&format!("{}/file.jsonl", server.base_url), None)
        .await
        .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert!(
        error
            .to_string()
            .contains("AIPERF_DATASET_REMOTE_CACHE_DIR")
    );
    assert_eq!(server.requests.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn a_symlinked_root_and_a_replaceable_ancestor_are_refused() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_symlinked_root_and_a_replaceable_ancestor_are_refused"
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let temporary = trusted_tempdir();
    let real = temporary.path().join("real");
    let link = temporary.path().join("link");
    std::fs::create_dir(&real).unwrap();
    std::os::unix::fs::symlink(&real, &link).unwrap();
    set_test_cache(&link);
    let server = Server::start(vec![Route::new("/trace.jsonl", 200, TRACE.to_owned())]);
    let error = resolve_input_file(&format!("{}/trace.jsonl", server.base_url), None)
        .await
        .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert_eq!(server.requests.load(Ordering::Relaxed), 0);

    let writable = temporary.path().join("writable");
    std::fs::create_dir(&writable).unwrap();
    std::fs::set_permissions(&writable, std::fs::Permissions::from_mode(0o777)).unwrap();
    set_test_cache(&writable.join("cache"));
    let error = resolve_input_file(&format!("{}/ancestor.jsonl", server.base_url), None)
        .await
        .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert!(error.what.contains("sticky"), "{error}");
    assert_eq!(server.requests.load(Ordering::Relaxed), 0);

    let linked_parent = temporary.path().join("linked-parent");
    std::os::unix::fs::symlink(&real, &linked_parent).unwrap();
    let linked_root = temporary
        .path()
        .canonicalize()
        .unwrap()
        .join("linked-parent")
        .join("cache");
    // Preserve the linked ancestor itself; set_test_cache canonicalizes ordinary
    // existing ancestors so their platform temp aliases do not trigger a refusal.
    // SAFETY: this test runs in its own isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_CACHE_DIR", linked_root) };
    let error = resolve_input_file(&format!("{}/linked.jsonl", server.base_url), None)
        .await
        .unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert!(
        error
            .to_string()
            .contains("AIPERF_DATASET_REMOTE_CACHE_DIR")
    );
    assert_eq!(server.requests.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn a_missing_root_is_created_private_and_a_warm_304_still_works() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_missing_root_is_created_private_and_a_warm_304_still_works"
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::MetadataExt;
    let temporary = trusted_tempdir();
    let root = temporary.path().join("nested").join("cache");
    set_test_cache(&root);
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(std::fs::metadata(&root).unwrap().mode() & 0o077, 0);
    let warm = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(warm.local_path, cold.local_path);
    assert_eq!(server.not_modified.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn a_root_that_becomes_untrusted_never_serves_planted_matching_bytes() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_root_that_becomes_untrusted_never_serves_planted_matching_bytes"
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let temporary = trusted_tempdir();
    let root = temporary.path().join("cache");
    set_test_cache(&root);
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    std::fs::write(&cold.local_path, CHANGED_TRACE).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o777)).unwrap();
    let requests = server.requests.load(Ordering::Relaxed);
    let error = resolve_input_file(&reference, None).await.unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);
    assert_eq!(
        std::fs::read_to_string(&cold.local_path).unwrap(),
        CHANGED_TRACE
    );
}

#[cfg(unix)]
#[tokio::test]
async fn self_consistent_planted_metadata_and_bytes_never_bypass_unsafe_root_refusal() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::self_consistent_planted_metadata_and_bytes_never_bypass_unsafe_root_refusal"
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    let temporary = trusted_tempdir();
    let root = temporary.path().join("cache");
    set_test_cache(&root);
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    std::fs::write(&cold.local_path, CHANGED_TRACE).unwrap();
    let metadata = cold.local_path.parent().unwrap().join("entry.json");
    let mut entry: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&metadata).unwrap()).unwrap();
    entry["data"]["sha256"] = sha256_hex(CHANGED_TRACE.as_bytes()).into();
    entry["data"]["size_bytes"] = (CHANGED_TRACE.len() as u64).into();
    std::fs::write(&metadata, serde_json::to_vec(&entry).unwrap()).unwrap();
    std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o777)).unwrap();
    let requests = server.requests.load(Ordering::Relaxed);

    let error = resolve_input_file(&reference, None).await.unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::UnsafePath);
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);
}

#[cfg(unix)]
#[tokio::test]
async fn offline_mode_serves_a_verified_warm_entry_without_network_requests() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::offline_mode_serves_a_verified_warm_entry_without_network_requests"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    set_test_cache(&temporary.path().join("cache"));
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
        sha256_hex(TRACE.as_bytes())
    );
    let server = Server::start(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag("/trace.jsonl.aiperf.json", 200, sidecar, "\"sidecar-v1\""),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    let requests = server.requests.load(Ordering::Relaxed);
    // SAFETY: this test runs in an isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "yes") };
    let warm = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(warm.local_path, cold.local_path);
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);

    let missing = format!("{}/missing.jsonl", server.base_url);
    let error = resolve_input_file(&missing, None).await.unwrap_err();
    assert!(error.what.contains("offline mode"), "{error}");
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);

    let wrong_pin = format!("{reference}#sha256={}", "0".repeat(64));
    let error = resolve_input_file(&wrong_pin, None).await.unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::ChecksumMismatch, "{error:?}");
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);
}

#[cfg(unix)]
#[tokio::test]
async fn hardlinked_or_writable_cache_artifacts_fail_offline_without_network() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::hardlinked_or_writable_cache_artifacts_fail_offline_without_network"
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    for artifact in ["entry", "entry-mode", "data", "sidecar"] {
        // SAFETY: this test runs in one isolated child and resets the mode for
        // each independently populated cache.
        unsafe { std::env::remove_var("AIPERF_DATASET_REMOTE_OFFLINE") };
        let temporary = trusted_tempdir();
        set_test_cache(temporary.path());
        let sidecar = format!(
            "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
            sha256_hex(TRACE.as_bytes())
        );
        let server = Server::start(vec![
            Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
            Route::with_etag("/trace.jsonl.aiperf.json", 200, sidecar, "\"sidecar-v1\""),
        ]);
        let reference = format!("{}/trace.jsonl", server.base_url);
        let cold = resolve_input_file(&reference, None).await.unwrap();
        let parent = cold.local_path.parent().unwrap();
        let artifact_path = match artifact {
            "entry" | "entry-mode" => parent.join("entry.json"),
            "data" => cold.local_path.clone(),
            "sidecar" => parent.join(format!(
                "sidecar.{}.json",
                cold.manifest_sha256.as_deref().unwrap()
            )),
            _ => unreachable!(),
        };
        if artifact == "entry-mode" {
            std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o777)).unwrap();
        } else {
            std::fs::hard_link(&artifact_path, temporary.path().join("planted-link")).unwrap();
        }
        let requests = server.requests.load(Ordering::Relaxed);
        // SAFETY: this test runs in an isolated child process.
        unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "1") };
        let error = resolve_input_file(&reference, None).await.unwrap_err();
        assert!(
            matches!(
                error.kind,
                RemoteErrorKind::NotFound | RemoteErrorKind::UnsafePath
            ),
            "{artifact}: {error}"
        );
        assert_eq!(
            server.requests.load(Ordering::Relaxed),
            requests,
            "{artifact} must fail before any origin request"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn distinct_public_pins_reuse_their_own_offline_bytes() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::distinct_public_pins_reuse_their_own_offline_bytes"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    set_test_cache(&temporary.path().join("cache"));
    let server = Server::start(vec![Route::new("/trace.jsonl", 200, TRACE.to_owned())]);
    let base = format!("{}/trace.jsonl", server.base_url);
    let first = format!("{base}#sha256={}", sha256_hex(TRACE.as_bytes()));
    resolve_input_file(&first, None).await.unwrap();
    server.set_route(Route::new("/trace.jsonl", 200, CHANGED_TRACE.to_owned()));
    let second = format!("{base}#sha256={}", sha256_hex(CHANGED_TRACE.as_bytes()));
    resolve_input_file(&second, None).await.unwrap();
    let requests = server.requests.load(Ordering::Relaxed);

    // SAFETY: this test runs in an isolated child process.
    unsafe { std::env::set_var("AIPERF_DATASET_REMOTE_OFFLINE", "1") };
    let first = resolve_input_file(&first, None).await.unwrap();
    let second = resolve_input_file(&second, None).await.unwrap();
    assert_eq!(std::fs::read_to_string(first.local_path).unwrap(), TRACE);
    assert_eq!(
        std::fs::read_to_string(second.local_path).unwrap(),
        CHANGED_TRACE
    );
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);
}

#[tokio::test]
async fn url_userinfo_basic_auth_is_sent_on_head_sidecar_and_data_requests() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::url_userinfo_basic_auth_is_sent_on_head_sidecar_and_data_requests"
    )) {
        return;
    }
    let server = Server::start(vec![Route::new("/trace.jsonl", 200, TRACE.to_owned())]);
    let authority = server.base_url.trim_start_matches("http://");
    let reference = format!("http://user:pass@{authority}/trace.jsonl");
    let resolved = resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(std::fs::read_to_string(resolved.local_path).unwrap(), TRACE);
    let observations = server.observations.lock().unwrap();
    assert!(!observations.is_empty());
    assert_eq!(observations[0].0, "HEAD");
    assert!(
        observations
            .iter()
            .all(|(_, _, authorization)| authorization == "Basic dXNlcjpwYXNz"),
        "every request must carry URL-derived Basic auth: {observations:?}"
    );
}

#[tokio::test]
async fn source_userinfo_refuses_a_foreign_redirect_before_the_destination() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::source_userinfo_refuses_a_foreign_redirect_before_the_destination"
    )) {
        return;
    }
    let destination = Server::start(vec![Route::new(
        "/destination.jsonl",
        200,
        TRACE.to_owned(),
    )]);
    let source = Server::start(vec![
        Route::new("/trace.jsonl", 302, String::new())
            .with_location(format!("{}/destination.jsonl", destination.base_url)),
    ]);
    let authority = source.base_url.trim_start_matches("http://");
    let reference = format!("http://user:pass@{authority}/trace.jsonl");
    resolve_input_file(&reference, None)
        .await
        .expect_err("an authenticated source must not follow a foreign redirect");
    assert_eq!(destination.requests.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn declared_over_limit_responses_are_refused_before_body_or_cache_publication() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::declared_over_limit_responses_are_refused_before_body_or_cache_publication"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    let root = temporary.path().join("cache");
    set_test_cache(&root);
    let server = Server::start(vec![
        Route::new("/trace.jsonl", 200, TRACE.to_owned()).with_declared_length(8_589_934_593),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let error = resolve_input_file(&reference, None).await.unwrap_err();
    assert_eq!(error.kind, RemoteErrorKind::NotFound);
    assert_eq!(error.stage.as_str(), "materialize");
    assert_eq!(server.observations.lock().unwrap().len(), 1);
    for entry in std::fs::read_dir(&root).unwrap() {
        let path = entry.unwrap().path();
        assert!(path.is_dir(), "only cache entry directories may exist");
        for artifact in std::fs::read_dir(path).unwrap() {
            assert_eq!(
                artifact.unwrap().file_name(),
                ".download.lock",
                "only the acquisition lock may remain; no cache content is published"
            );
        }
    }
}

#[tokio::test]
async fn concurrent_resolves_publish_one_full_download() {
    if isolated_with_temporary_cache(concat!(
        module_path!(),
        "::concurrent_resolves_publish_one_full_download"
    )) {
        return;
    }
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let (first, second) = tokio::join!(
        resolve_input_file(&reference, None),
        resolve_input_file(&reference, None)
    );
    first.unwrap();
    second.unwrap();
    // A later independent resolve must also return the verified fresh entry,
    // not issue a conditional GET as proof of freshness.
    resolve_input_file(&reference, None).await.unwrap();
    assert_eq!(server.not_modified.load(Ordering::Relaxed), 0);
    let full_downloads = server
        .observations
        .lock()
        .unwrap()
        .iter()
        .filter(|(method, path, _)| method == "GET" && path == "/trace.jsonl")
        .count();
    assert_eq!(full_downloads, 1);
}

#[cfg(unix)]
#[tokio::test]
async fn planted_data_and_sidecar_links_are_replaced_without_touching_targets() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::planted_data_and_sidecar_links_are_replaced_without_touching_targets"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    set_test_cache(&temporary.path().join("cache"));
    let sidecar = format!(
        "{{\"aiperf_manifest_version\":1,\"format\":\"mooncake_trace\",\"sha256\":\"{}\"}}",
        sha256_hex(TRACE.as_bytes())
    );
    let server = Server::start(vec![
        Route::with_etag("/trace.jsonl", 200, TRACE.to_owned(), "\"v1\""),
        Route::with_etag(
            "/trace.jsonl.aiperf.json",
            200,
            sidecar.clone(),
            "\"sidecar-v1\"",
        ),
    ]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    let entry = cold.local_path.parent().unwrap();
    let cached_sidecar = entry.join(format!("sidecar.{}.json", sha256_hex(sidecar.as_bytes())));
    let data_target = temporary.path().join("data-target");
    let sidecar_target = temporary.path().join("sidecar-target");
    std::fs::write(&data_target, b"data target unchanged").unwrap();
    std::fs::write(&sidecar_target, b"sidecar target unchanged").unwrap();
    std::fs::remove_file(&cold.local_path).unwrap();
    std::fs::remove_file(&cached_sidecar).unwrap();
    std::os::unix::fs::symlink(&data_target, &cold.local_path).unwrap();
    std::os::unix::fs::symlink(&sidecar_target, &cached_sidecar).unwrap();

    let warm = resolve_input_file(&reference, None).await.unwrap();

    assert_eq!(std::fs::read_to_string(warm.local_path).unwrap(), TRACE);
    assert_eq!(std::fs::read_to_string(cached_sidecar).unwrap(), sidecar);
    assert_eq!(
        std::fs::read(data_target).unwrap(),
        b"data target unchanged"
    );
    assert_eq!(
        std::fs::read(sidecar_target).unwrap(),
        b"sidecar target unchanged"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_symlinked_entry_directory_is_refused_before_a_warm_request() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::a_symlinked_entry_directory_is_refused_before_a_warm_request"
        ),
        &[],
    ) {
        return;
    }
    let temporary = trusted_tempdir();
    set_test_cache(&temporary.path().join("cache"));
    let server = Server::start(vec![Route::with_etag(
        "/trace.jsonl",
        200,
        TRACE.to_owned(),
        "\"v1\"",
    )]);
    let reference = format!("{}/trace.jsonl", server.base_url);
    let cold = resolve_input_file(&reference, None).await.unwrap();
    let entry = cold.local_path.parent().unwrap().to_owned();
    let renamed = temporary.path().join("entry-real");
    std::fs::rename(&entry, &renamed).unwrap();
    std::os::unix::fs::symlink(&renamed, &entry).unwrap();
    let requests = server.requests.load(Ordering::Relaxed);

    let error = resolve_input_file(&reference, None).await.unwrap_err();

    assert_eq!(
        error.kind,
        RemoteErrorKind::UnsafePath,
        "{error}; origin requests before={requests} after={}",
        server.requests.load(Ordering::Relaxed)
    );
    assert!(
        error
            .to_string()
            .contains("AIPERF_DATASET_REMOTE_CACHE_DIR")
    );
    assert_eq!(server.requests.load(Ordering::Relaxed), requests);
}
