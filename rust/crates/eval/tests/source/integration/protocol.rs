// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use std::{
    cell::RefCell,
    collections::VecDeque,
    io::{Read, Write},
    net::TcpListener,
    thread,
    time::Duration,
};

use aiperf_eval::source::hub::{
    HubClient, HubError,
    config::{HubConfig, Service},
    transport::{HttpTransport, HubRequest, HubResponse, HubTransport},
};
use serde_json::{Value, json};

#[derive(Default)]
struct Fake {
    responses: RefCell<VecDeque<Result<HubResponse, HubError>>>,
    requests: RefCell<Vec<HubRequest>>,
    delays: RefCell<Vec<Duration>>,
}
impl Fake {
    fn new(responses: Vec<(u16, Value)>) -> Self {
        Self {
            responses: RefCell::new(
                responses
                    .into_iter()
                    .map(|(status, value)| {
                        Ok(HubResponse {
                            status,
                            body: serde_json::to_vec(&value).unwrap(),
                            retry_after: None,
                            location: None,
                            upload_offset: None,
                        })
                    })
                    .collect(),
            ),
            ..Self::default()
        }
    }
}
impl HubTransport for &Fake {
    fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
        self.requests.borrow_mut().push(request);
        self.responses
            .borrow_mut()
            .pop_front()
            .expect("unexpected wire request")
    }
    fn retry_delay(&self, delay: Duration) {
        self.delays.borrow_mut().push(delay);
    }
}

fn archive() -> Value {
    json!({"id":"task-version", "archive_path":"example/task/hash/dist.tar.gz", "content_hash":"a".repeat(64), "revision":3, "future_field":true})
}

#[test]
fn anonymous_legacy_uses_the_distinct_service_and_tolerates_upstream_fields() {
    let fake = Fake::new(vec![(
        200,
        json!({"name":"swebenchpro", "version":"1.0", "description":null,
        "tasks":[{"name":"vue.$destroy", "git_url":"https://example.invalid/tasks", "git_commit_id":"HEAD", "path":"tasks/x", "extra":1}],
        "metrics":[{"name":"mean", "kwargs":{}}], "new_upstream_field":true}),
    )]);
    let mut config = HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-private-key-never-needed-for-legacy".into());
    let client = HubClient::with_transport(config, &fake);
    let dataset = client.legacy_dataset("swebenchpro", "1.0").unwrap();
    assert_eq!(dataset.tasks[0].git_commit_id.as_deref(), Some("HEAD"));
    assert_eq!(dataset.tasks[0].name, "vue.$destroy");
    assert_eq!(dataset.metrics.len(), 1);
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].url.host_str(),
        Some("hlqxxzsirfrgeqasvaps.supabase.co")
    );
    assert_eq!(requests[0].url.path(), "/rest/v1/rpc/get_dataset");
    assert!(requests[0].url.query().is_none());
    assert!(
        !requests[0]
            .headers
            .iter()
            .any(|(_, value)| value.contains("synthetic-private"))
    );
    assert!(!String::from_utf8_lossy(&requests[0].body).contains("synthetic-private"));
}

#[test]
fn package_membership_paginates_and_preserves_inaccessible_edges() {
    let first_page = (0..1000).map(|index| json!({"task_version_id":format!("{index:04}"),
        "task_version":{"content_hash":"b".repeat(64), "package":{"name":format!("task-{index}"),"org":{"name":"Example"}}}})).collect::<Vec<_>>();
    let fake = Fake::new(vec![
        (
            200,
            json!([{"package":{"name":"suite","org":{"name":"Example"}},"dataset_version":{"id":"dataset-id","content_hash":"c".repeat(64),"revision":4}}]),
        ),
        (200, json!(first_page)),
        (200, json!([{"task_version_id":"1000","task_version":null}])),
        (
            200,
            json!([{"path":"metric.py","storage_path":"suite/metric.py","content_hash":"d".repeat(64)}]),
        ),
    ]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let dataset = client.package_dataset("Example/suite", "stable").unwrap();
    assert_eq!(dataset.tasks.len(), 1001);
    assert!(dataset.tasks[1000].task_version.is_none());
    assert_eq!(dataset.files[0].path, "metric.py");
    let requests = fake.requests.borrow();
    assert_eq!(
        requests.len(),
        4,
        "metadata must not fetch any task archive"
    );
    assert!(
        requests
            .iter()
            .all(|request| request.url.host_str() == Some("ofhuhcpkvzjlejydnvyd.supabase.co"))
    );
    assert!(
        requests[2]
            .url
            .query_pairs()
            .any(|(name, value)| name == "offset" && value == "1000")
    );
}

#[test]
fn package_tags_revisions_and_digests_use_the_oracle_query_paths() {
    for (reference, table, field, value) in [
        ("", "dataset_version_tag", "tag", "latest"),
        ("0003", "dataset_version", "revision", "3"),
        ("sha256:abcdef", "dataset_version", "content_hash", "abcdef"),
        (
            "arbitrary-tag_spelling",
            "dataset_version_tag",
            "tag",
            "arbitrary-tag_spelling",
        ),
    ] {
        let version = json!({"id":"dataset-id", "content_hash":"b".repeat(64)});
        let row = if table == "dataset_version_tag" {
            json!({"dataset_version":version})
        } else {
            version
        };
        let fake = Fake::new(vec![
            (200, json!([row])),
            (200, json!([])),
            (200, json!([])),
        ]);
        let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
        assert!(client.package_dataset("org/suite", reference).is_ok());
        let requests = fake.requests.borrow();
        assert_eq!(requests[0].url.path(), format!("/rest/v1/{table}"));
        assert!(
            requests[0]
                .url
                .query_pairs()
                .any(|(key, content)| key == field && content == format!("eq.{value}"))
        );
    }
}

#[test]
fn private_key_exchange_and_expired_jwt_refresh_do_not_downgrade_to_anonymous() {
    let fake = Fake::new(vec![
        (200, json!({"access_token":"jwt-one", "expires_in":3600})),
        (
            401,
            json!({"code":"PGRST303", "message":"synthetic untrusted error body"}),
        ),
        (200, json!({"access_token":"jwt-two", "expires_in":3600})),
        (200, archive()),
    ]);
    let mut config = HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-personal-key".into());
    let client = HubClient::with_transport(config, &fake);
    assert_eq!(
        client
            .task_archive("org/task", "sha256:pin")
            .unwrap()
            .revision,
        Some(3)
    );
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].url.path(), "/functions/v1/api-key-exchange");
    assert_eq!(
        serde_json::from_slice::<Value>(&requests[0].body).unwrap()["api_key"],
        "synthetic-personal-key"
    );
    assert!(
        requests[1]
            .headers
            .iter()
            .any(|(name, value)| name == "Authorization" && value == "Bearer jwt-one")
    );
    assert!(
        requests[3]
            .headers
            .iter()
            .any(|(name, value)| name == "Authorization" && value == "Bearer jwt-two")
    );
    assert!(!String::from_utf8_lossy(&requests[3].body).contains("synthetic-personal-key"));
    assert_eq!(*fake.delays.borrow(), vec![Duration::from_millis(500)]);
}

#[test]
fn definitive_key_rejection_is_not_retried_or_echoed() {
    let fake = Fake::new(vec![(
        403,
        json!({"message":"synthetic-personal-key secret canary"}),
    )]);
    let mut config = HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-personal-key".into());
    let client = HubClient::with_transport(config, &fake);
    let error = client
        .task_archive("org/task", "latest")
        .unwrap_err()
        .to_string();
    assert!(error.contains("403"));
    assert!(!error.contains("synthetic-personal-key"));
    assert!(!error.contains("canary"));
    assert_eq!(fake.requests.borrow().len(), 1);
    assert!(fake.delays.borrow().is_empty());
}

#[test]
fn package_network_retries_match_the_oracle_backoff_without_task_mutation() {
    let fake = Fake::default();
    fake.responses.borrow_mut().extend([
        Err(HubError::Transport("connect")),
        Err(HubError::Transport("timeout")),
        Ok(HubResponse {
            status: 200,
            body: serde_json::to_vec(&archive()).unwrap(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }),
    ]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    assert!(client.task_archive("org/task", "latest").is_ok());
    assert_eq!(fake.requests.borrow().len(), 3);
    // Deterministic jitter draws 0 and 1 add 0ms and 31ms to the oracle backoff.
    assert_eq!(
        *fake.delays.borrow(),
        vec![Duration::from_millis(500), Duration::from_millis(1031)]
    );
}

#[test]
fn package_discovery_uses_small_complete_pages() {
    let page = (0..100)
        .map(|index| json!({"name":format!("suite-{index}"), "org":{"name":"example"}}))
        .collect::<Vec<_>>();
    let fake = Fake::new(vec![
        (200, json!(page)),
        (200, json!([{"name":"last","org":{"name":"example"}}])),
    ]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    assert_eq!(client.list_package_datasets().unwrap().len(), 101);
    let requests = fake.requests.borrow();
    assert!(
        requests[0]
            .url
            .query_pairs()
            .any(|(key, value)| key == "limit" && value == "100")
    );
    assert!(
        requests[1]
            .url
            .query_pairs()
            .any(|(key, value)| key == "offset" && value == "100")
    );
}

#[test]
fn package_read_retries_transient_service_failures_but_not_permission_refusals() {
    let fake = Fake::new(vec![
        (500, json!({"code":"57014","message":"statement timeout"})),
        (200, archive()),
    ]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    assert!(client.task_archive("org/task", "sha256:pin").is_ok());
    assert_eq!(fake.requests.borrow().len(), 2);
    assert_eq!(*fake.delays.borrow(), vec![Duration::from_millis(500)]);
    let fake = Fake::new(vec![(403, json!({"message":"inaccessible"}))]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    assert!(matches!(
        client.task_archive("org/task", "latest"),
        Err(HubError::Http(403))
    ));
    assert_eq!(fake.requests.borrow().len(), 1);
}

fn serve_once(
    status: &str,
    extra_headers: &str,
    body: &[u8],
) -> (String, thread::JoinHandle<String>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let response = format!(
        "HTTP/1.1 {status}\r\nContent-Length: {}\r\n{extra_headers}Connection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    let body = body.to_vec();
    let handle = thread::spawn(move || {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(3)))
                        .unwrap();
                    let mut request = [0_u8; 8192];
                    let count = stream.read(&mut request).unwrap();
                    stream.write_all(&response).unwrap();
                    let _ = stream.write_all(&body);
                    return String::from_utf8_lossy(&request[..count]).into_owned();
                }
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && std::time::Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(5))
                }
                Err(error) => panic!("loopback request missing: {error}"),
            }
        }
    });
    (format!("http://{address}"), handle)
}

#[test]
fn native_http_reads_loopback_and_does_not_follow_redirects() {
    let (url, server) = serve_once("200 OK", "", br#"[{"version":"1.0"}]"#);
    let mut config = HubConfig::anonymous().unwrap();
    config.legacy = Service::new(&url, "public-routing-key".into()).unwrap();
    let client = HubClient::new(config).unwrap();
    assert_eq!(client.legacy_versions("suite").unwrap(), vec!["1.0"]);
    assert!(server.join().unwrap().starts_with("GET /rest/v1/dataset?"));
    let (url, server) = serve_once(
        "302 Found",
        "Location: https://must-not-follow.example.invalid/\r\n",
        b"",
    );
    let mut config = HubConfig::anonymous().unwrap();
    config.legacy = Service::new(&url, "public-routing-key".into()).unwrap();
    let error = HubClient::new(config)
        .unwrap()
        .legacy_versions("suite")
        .unwrap_err();
    assert!(matches!(error, HubError::Http(302)));
    server.join().unwrap();
}

#[test]
fn native_http_refuses_oversized_responses_before_json_decoding() {
    let (url, server) = serve_once("200 OK", "", b"12345");
    let transport = HttpTransport::new().unwrap();
    let error = transport
        .send(HubRequest {
            method: reqwest::Method::GET,
            url: url.parse().unwrap(),
            headers: Vec::new(),
            body: Vec::new(),
            max_bytes: 4,
            timeout: Duration::from_secs(3),
        })
        .err()
        .unwrap();
    assert!(matches!(error, HubError::ResponseTooLarge));
    server.join().unwrap();
}

#[test]
fn download_retries_one_transient_failure_then_succeeds() {
    let fake = Fake::default();
    fake.responses.borrow_mut().extend([
        Ok(HubResponse {
            status: 503,
            body: b"{}".to_vec(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }),
        Ok(HubResponse {
            status: 200,
            body: b"archive-bytes".to_vec(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }),
    ]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    let body = client
        .download("example/task/hash/dist.tar.gz", 1024)
        .unwrap();
    assert_eq!(body, b"archive-bytes");
    let requests = fake.requests.borrow();
    assert_eq!(
        requests.len(),
        2,
        "one transient 503 must not abort a download"
    );
    assert!(requests.iter().all(|request| request.url.path()
        == "/storage/v1/object/authenticated/packages/example/task/hash/dist.tar.gz"));
    drop(requests);
    assert_eq!(*fake.delays.borrow(), vec![Duration::from_millis(500)]);
}

#[test]
fn download_exhausts_its_bounded_retries_on_persistent_failures() {
    let fake = Fake::new(vec![(503, json!({})), (503, json!({})), (503, json!({}))]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    assert!(matches!(
        client.download("example/task/hash/dist.tar.gz", 1024),
        Err(HubError::Http(503))
    ));
    assert_eq!(fake.requests.borrow().len(), 3);
}

#[test]
fn retry_after_is_honored_as_a_floor_on_transient_responses() {
    let fake = Fake::default();
    fake.responses.borrow_mut().extend([
        Ok(HubResponse {
            status: 429,
            body: b"{}".to_vec(),
            retry_after: Some(Duration::from_secs(2)),
            location: None,
            upload_offset: None,
        }),
        Ok(HubResponse {
            status: 200,
            body: b"ok".to_vec(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }),
    ]);
    let client = HubClient::with_transport(HubConfig::anonymous().unwrap(), &fake);
    assert_eq!(
        client
            .download("example/task/hash/dist.tar.gz", 16)
            .unwrap(),
        b"ok"
    );
    // First jitter draw is zero, so the delay is exactly the Retry-After floor.
    assert_eq!(*fake.delays.borrow(), vec![Duration::from_secs(2)]);
}

/// Thread-safe fake that answers the key exchange once per call, slowly, so a
/// concurrent refresh overlaps; every other path returns opaque bytes.
struct SyncFake {
    exchanges: std::sync::atomic::AtomicUsize,
}
impl HubTransport for &SyncFake {
    fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
        if request
            .url
            .path()
            .ends_with("/functions/v1/api-key-exchange")
        {
            self.exchanges
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            thread::sleep(Duration::from_millis(100));
            Ok(HubResponse {
                status: 200,
                body: serde_json::to_vec(&json!({"access_token":"jwt-shared","expires_in":3600}))
                    .unwrap(),
                retry_after: None,
                location: None,
                upload_offset: None,
            })
        } else {
            Ok(HubResponse {
                status: 200,
                body: b"bytes".to_vec(),
                retry_after: None,
                location: None,
                upload_offset: None,
            })
        }
    }
    fn retry_delay(&self, _delay: Duration) {}
}

#[test]
fn concurrent_bearer_refresh_is_single_flight() {
    let fake = SyncFake {
        exchanges: std::sync::atomic::AtomicUsize::new(0),
    };
    let mut config = HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-personal-key".into());
    let client = HubClient::with_transport(config, &fake);
    let barrier = std::sync::Barrier::new(8);
    thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                barrier.wait();
                client.download("org/task/hash/dist.tar.gz", 64).unwrap();
            });
        }
    });
    assert_eq!(
        fake.exchanges.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "concurrent workers must share one key exchange"
    );
}

/// A delayed rejection of a stale bearer must not invalidate the fresher
/// token another worker's refresh already installed: thread A's request
/// presents jwt-1 and blocks inside the transport while thread B's identical
/// request is rejected (clearing jwt-1) and refreshes to jwt-2; when A's
/// delayed rejection is then processed, the cached jwt-2 must survive and
/// A's retry must reuse it without a third exchange.
#[test]
fn a_delayed_bearer_rejection_does_not_clear_a_fresher_token() {
    use std::sync::{Barrier, Mutex};
    struct RaceFake {
        exchanges: Mutex<usize>,
        stale_seen: Mutex<usize>,
        arrived: Barrier,
        release: Barrier,
    }
    impl HubTransport for &RaceFake {
        fn send(&self, request: HubRequest) -> Result<HubResponse, HubError> {
            if request
                .url
                .path()
                .ends_with("/functions/v1/api-key-exchange")
            {
                let mut exchanges = self.exchanges.lock().unwrap();
                *exchanges += 1;
                let token = format!("jwt-{}", *exchanges);
                return Ok(HubResponse {
                    status: 200,
                    body: serde_json::to_vec(&json!({"access_token": token, "expires_in": 3600}))
                        .unwrap(),
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                });
            }
            let presented = request
                .headers
                .iter()
                .find(|(name, _)| name == "Authorization")
                .map(|(_, value)| value.as_str())
                .unwrap_or_default()
                .to_owned();
            if presented == "Bearer jwt-1" {
                let mut stale = self.stale_seen.lock().unwrap();
                *stale += 1;
                let first = *stale == 1;
                drop(stale);
                if first {
                    // Thread A: hold the in-flight rejection until thread B's
                    // whole refresh cycle has completed.
                    self.arrived.wait();
                    self.release.wait();
                }
                return Ok(HubResponse {
                    status: 401,
                    body: serde_json::to_vec(&json!({"code":"PGRST303"})).unwrap(),
                    retry_after: None,
                    location: None,
                    upload_offset: None,
                });
            }
            Ok(HubResponse {
                status: 200,
                body: b"archive-bytes".to_vec(),
                retry_after: None,
                location: None,
                upload_offset: None,
            })
        }
        fn retry_delay(&self, _delay: Duration) {}
    }
    let fake = RaceFake {
        exchanges: Mutex::new(0),
        stale_seen: Mutex::new(0),
        arrived: Barrier::new(2),
        release: Barrier::new(2),
    };
    let mut config = HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-personal-key".into());
    let client = HubClient::with_transport(config, &fake);
    thread::scope(|scope| {
        let delayed = scope.spawn(|| client.download("org/task/hash/dist.tar.gz", 64));
        // Wait until the delayed request is in flight holding jwt-1.
        fake.arrived.wait();
        // A concurrent request with the same stale token is rejected, clears
        // it, refreshes to jwt-2 and completes.
        assert_eq!(
            client.download("org/task/hash/dist.tar.gz", 64).unwrap(),
            b"archive-bytes"
        );
        // Only now does the first request's delayed rejection arrive.
        fake.release.wait();
        assert_eq!(delayed.join().unwrap().unwrap(), b"archive-bytes");
    });
    assert_eq!(
        *fake.stale_seen.lock().unwrap(),
        2,
        "both requests presented the stale jwt-1"
    );
    assert_eq!(
        *fake.exchanges.lock().unwrap(),
        2,
        "the delayed rejection did not clear the fresher jwt-2: no third exchange ran"
    );
}

#[test]
fn native_http_carries_the_bounded_retry_after_hint() {
    let (url, server) = serve_once("429 Too Many Requests", "Retry-After: 2\r\n", b"{}");
    let transport = HttpTransport::new().unwrap();
    let response = transport
        .send(HubRequest {
            method: reqwest::Method::GET,
            url: url.parse().unwrap(),
            headers: Vec::new(),
            body: Vec::new(),
            max_bytes: 1024,
            timeout: Duration::from_secs(3),
        })
        .unwrap();
    assert_eq!(response.status, 429);
    assert_eq!(response.retry_after, Some(Duration::from_secs(2)));
    server.join().unwrap();
}

#[test]
fn credentials_cannot_be_sent_to_insecure_or_credential_embedded_service_urls() {
    for url in [
        "http://remote.example.invalid",
        "https://user:secret@example.invalid",
        "https://example.invalid?key=secret",
        "file:///tmp/service",
    ] {
        assert!(Service::new(url, "public".into()).is_err());
    }
    assert!(Service::new("http://127.0.0.1:8000", "public".into()).is_ok());
}
