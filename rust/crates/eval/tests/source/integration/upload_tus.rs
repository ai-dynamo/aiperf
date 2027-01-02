// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Wire-fake tests for the TUS resumable subset and the small-object
//! endpoint (the oracle's TUS resumable and small-object upload storage):
//! creation metadata, sidecar resume and stale-sidecar recreation,
//! already-exists skips, the per-chunk re-HEAD resync, the one-shot 401
//! forced refresh, and the strict-offset rule — a PATCH lacking
//! `Upload-Offset` is a protocol error, never an assumed full chunk.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::io::Write;
use std::time::Duration;

use aiperf_eval::source::hub::transport::{HubRequest, HubResponse, HubTransport};
use aiperf_eval::source::hub::upload::UploadError;
use aiperf_eval::source::hub::upload::tus::{
    CHUNK_SIZE, SmallUploadOutcome, TusOutcome, upload_resumable, upload_small_object,
};
use aiperf_eval::source::hub::{HubClient, HubError};
use serde_json::{Value, json};

#[derive(Default)]
struct Fake {
    responses: RefCell<VecDeque<Result<HubResponse, HubError>>>,
    requests: RefCell<Vec<HubRequest>>,
    delays: RefCell<Vec<Duration>>,
}

impl Fake {
    fn respond(&self, status: u16, body: Value) {
        self.responses.borrow_mut().push_back(Ok(HubResponse {
            status,
            body: serde_json::to_vec(&body).unwrap(),
            retry_after: None,
            location: None,
            upload_offset: None,
        }));
    }

    fn respond_tus(&self, status: u16, location: Option<&str>, upload_offset: Option<&str>) {
        self.respond_tus_body(status, b"", location, upload_offset);
    }

    fn respond_tus_body(
        &self,
        status: u16,
        body: &[u8],
        location: Option<&str>,
        upload_offset: Option<&str>,
    ) {
        self.responses.borrow_mut().push_back(Ok(HubResponse {
            status,
            body: body.to_vec(),
            retry_after: None,
            location: location.map(str::to_owned),
            upload_offset: upload_offset.map(str::to_owned),
        }));
    }

    fn fail_transport(&self) {
        self.responses
            .borrow_mut()
            .push_back(Err(HubError::Transport("connect")));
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

fn exchange(fake: &Fake, token: &str) {
    fake.respond(200, json!({"access_token": token, "expires_in": 3600}));
}

fn hub_client(fake: &Fake) -> HubClient<&Fake> {
    let mut config = aiperf_eval::source::hub::config::HubConfig::anonymous().unwrap();
    config.api_key = Some("synthetic-personal-key".into());
    HubClient::with_transport(config, fake)
}

fn temp_file(size: usize) -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("trial.tar.gz");
    let mut handle = std::fs::File::create(&file).unwrap();
    handle.write_all(&vec![0xAB_u8; size]).unwrap();
    drop(handle);
    let sidecar = dir.path().join("trial.tar.gz.tus-url");
    (dir, file, sidecar)
}

fn header<'a>(request: &'a HubRequest, name: &str) -> Option<&'a str> {
    request
        .headers
        .iter()
        .find(|(key, _)| key.eq_ignore_ascii_case(name))
        .map(|(_, value)| value.as_str())
}

/// Decode the `Upload-Metadata` pairs into (key, value) owned strings.
fn metadata(request: &HubRequest) -> Vec<(String, String)> {
    use base64::Engine;
    header(request, "Upload-Metadata")
        .unwrap()
        .split(',')
        .map(|pair| {
            let (key, value) = pair.split_once(' ').unwrap();
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(value)
                .unwrap();
            (key.to_owned(), String::from_utf8(decoded).unwrap())
        })
        .collect()
}

#[test]
fn creation_then_chunks_then_sidecar_cleanup() {
    let (dir, file, sidecar) = temp_file(100);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(201, Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/upload-id-1"), None);
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t-1/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    assert!(!sidecar.exists(), "the sidecar is deleted on success");
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 3);
    let creation = &requests[1];
    assert_eq!(creation.method, reqwest::Method::POST);
    assert_eq!(
        creation.url.as_str(),
        "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable"
    );
    assert_eq!(header(creation, "Tus-Resumable"), Some("1.0.0"));
    assert_eq!(header(creation, "Upload-Length"), Some("100"));
    assert_eq!(
        metadata(creation),
        vec![
            ("bucketName".to_owned(), "results".to_owned()),
            (
                "objectName".to_owned(),
                "trials/t-1/trial.tar.gz".to_owned()
            ),
            (
                "contentType".to_owned(),
                "application/octet-stream".to_owned()
            ),
            ("cacheControl".to_owned(), "3600".to_owned()),
        ]
    );
    let patch = &requests[2];
    assert_eq!(patch.method, reqwest::Method::PATCH);
    assert_eq!(patch.url.path(), "/storage/v1/upload/resumable/upload-id-1");
    assert_eq!(header(patch, "Upload-Offset"), Some("0"));
    assert_eq!(
        header(patch, "Content-Type"),
        Some("application/offset+octet-stream")
    );
    assert_eq!(patch.body, vec![0xAB_u8; 100]);
    drop(requests);
    drop(dir);
}

#[test]
fn a_large_file_uploads_in_six_mebibyte_chunks() {
    let (dir, file, sidecar) = temp_file(CHUNK_SIZE + 100);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.respond_tus(204, None, Some(&CHUNK_SIZE.to_string()));
    fake.respond_tus(204, None, Some(&(CHUNK_SIZE + 100).to_string()));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[2].body.len(), CHUNK_SIZE);
    assert_eq!(header(&requests[2], "Upload-Offset"), Some("0"));
    assert_eq!(requests[3].body.len(), 100);
    assert_eq!(header(&requests[3], "Upload-Offset"), Some("6291456"));
    drop(requests);
    drop(dir);
}

#[test]
fn a_live_sidecar_resumes_from_the_authoritative_offset() {
    let (dir, file, sidecar) = temp_file(100);
    std::fs::write(&file, (0_u8..100).collect::<Vec<_>>()).unwrap();
    std::fs::write(
        &sidecar,
        "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up",
    )
    .unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(204, None, Some("40"));
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 3);
    assert_eq!(requests[1].method, reqwest::Method::HEAD);
    assert_eq!(requests[2].body, (40_u8..100).collect::<Vec<_>>());
    assert_eq!(header(&requests[2], "Upload-Offset"), Some("40"));
    drop(requests);
    drop(dir);
}

#[test]
fn a_live_sidecar_at_the_exact_file_length_is_already_complete() {
    let (dir, file, sidecar) = temp_file(100);
    std::fs::write(
        &sidecar,
        "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up",
    )
    .unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    assert!(!sidecar.exists(), "a completed upload clears its sidecar");
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 2, "only the exchange and resume HEAD occur");
    assert_eq!(requests[1].method, reqwest::Method::HEAD);
    assert!(
        requests
            .iter()
            .skip(1)
            .all(|request| request.body.is_empty())
    );
    drop(requests);
    drop(dir);
}

#[test]
fn a_resume_offset_beyond_the_file_length_fails_without_uploading() {
    let (dir, file, sidecar) = temp_file(100);
    let resume_url =
        "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up";
    std::fs::write(&sidecar, resume_url).unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(204, None, Some("101"));
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(
        matches!(error, UploadError::Hub(HubError::Protocol(message)) if message.contains("exceeds the local file length"))
    );
    assert_eq!(
        std::fs::read_to_string(&sidecar).unwrap(),
        resume_url,
        "the resume state survives for diagnosis or a later retry"
    );
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 2, "only the exchange and resume HEAD occur");
    assert_eq!(requests[1].method, reqwest::Method::HEAD);
    assert!(
        requests
            .iter()
            .all(|request| request.method != reqwest::Method::PATCH)
    );
    assert!(
        requests
            .iter()
            .skip(1)
            .all(|request| request.body.is_empty())
    );
    drop(requests);
    drop(dir);
}

#[test]
fn a_resync_offset_beyond_the_file_length_is_a_hard_error() {
    let (dir, file, sidecar) = temp_file(100);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.fail_transport();
    fake.respond_tus(204, None, Some("101"));
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(
        matches!(error, UploadError::Hub(HubError::Protocol(message)) if message.contains("exceeds the local file length"))
    );
    assert!(sidecar.exists(), "a failed upload retains its resume state");
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[2].method, reqwest::Method::PATCH);
    assert_eq!(requests[2].body, vec![0xAB_u8; 100]);
    assert_eq!(requests[3].method, reqwest::Method::HEAD);
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.method == reqwest::Method::PATCH)
            .count(),
        1,
        "the oversized resync offset does not start another PATCH"
    );
    drop(requests);
    drop(dir);
}

#[test]
fn a_stale_sidecar_is_discarded_and_recreated() {
    for status in [404_u16, 410] {
        let (dir, file, sidecar) = temp_file(10);
        std::fs::write(
            &sidecar,
            "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/stale",
        )
        .unwrap();
        let fake = Fake::default();
        exchange(&fake, "jwt-1");
        fake.respond_tus(status, None, None);
        fake.respond_tus(201, Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/fresh"), None);
        fake.respond_tus(204, None, Some("10"));
        let client = hub_client(&fake);
        let outcome = upload_resumable(
            &client,
            &file,
            "trials/t/trial.tar.gz",
            "application/octet-stream",
            &sidecar,
        )
        .unwrap();
        assert_eq!(outcome, TusOutcome::Uploaded);
        let requests = fake.requests.borrow();
        assert_eq!(requests[1].method, reqwest::Method::HEAD, "status {status}");
        assert_eq!(requests[2].method, reqwest::Method::POST, "status {status}");
        drop(requests);
        drop(dir);
    }
}

#[test]
fn an_already_exists_creation_is_a_success_skip() {
    for (status, body) in [
        (400_u16, b"{\"error\":\"already exists\"}".as_slice()),
        (409, b"Asset already exists"),
    ] {
        let (dir, file, sidecar) = temp_file(10);
        let fake = Fake::default();
        exchange(&fake, "jwt-1");
        fake.respond_tus_body(status, body, None, None);
        let client = hub_client(&fake);
        let outcome = upload_resumable(
            &client,
            &file,
            "trials/t/trial.tar.gz",
            "application/octet-stream",
            &sidecar,
        )
        .unwrap();
        assert_eq!(outcome, TusOutcome::AlreadyExists);
        assert_eq!(fake.requests.borrow().len(), 2, "no chunk is sent");
        drop(dir);
    }
}

#[test]
fn a_patch_without_upload_offset_is_a_protocol_error() {
    // Strictness divergence (ii): the oracle assumes the whole chunk landed;
    // natively the trial fails closed.
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.respond_tus(204, None, None);
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(
        matches!(error, UploadError::Hub(HubError::Protocol(message)) if message.contains("Upload-Offset"))
    );
    drop(dir);
}

#[test]
fn a_non_advancing_upload_offset_is_a_hard_error() {
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.respond_tus(204, None, Some("0"));
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(
        matches!(error, UploadError::Hub(HubError::Protocol(message)) if message.contains("did not advance"))
    );
    drop(dir);
}

#[test]
fn a_head_without_upload_offset_is_a_protocol_error() {
    let (dir, file, sidecar) = temp_file(10);
    std::fs::write(
        &sidecar,
        "https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up",
    )
    .unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(204, None, None);
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(matches!(error, UploadError::Hub(HubError::Protocol(_))));
    drop(dir);
}

#[test]
fn a_chunk_transport_error_resyncs_from_a_fresh_head() {
    let (dir, file, sidecar) = temp_file(100);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.fail_transport();
    // The resync HEAD reports 25 bytes already landed.
    fake.respond_tus(204, None, Some("25"));
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 5);
    assert_eq!(requests[3].method, reqwest::Method::HEAD);
    assert_eq!(requests[4].body.len(), 75);
    drop(requests);
    drop(dir);
}

#[test]
fn a_401_rotates_the_bearer_once_per_request() {
    // Labeled improvement (iii): the one-shot forced refresh applies without a
    // scoped token provider; the compare-and-clear names the presented token.
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.respond_tus(401, None, None);
    exchange(&fake, "jwt-2");
    fake.respond_tus(204, None, Some("10"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    let requests = fake.requests.borrow();
    assert_eq!(requests.len(), 5);
    assert_eq!(header(&requests[4], "Authorization"), Some("Bearer jwt-2"));
    drop(requests);
    drop(dir);
}

#[test]
fn a_persistent_401_is_not_retried_beyond_the_one_shot() {
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.respond_tus(401, None, None);
    exchange(&fake, "jwt-2");
    fake.respond_tus(401, None, None);
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(matches!(error, UploadError::Hub(HubError::Http(401))));
    // No outer retry: HTTP statuses are outside the oracle's retryable set.
    assert_eq!(fake.requests.borrow().len(), 5);
    assert!(fake.delays.borrow().is_empty());
    drop(dir);
}

#[test]
fn a_cross_origin_location_is_refused() {
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(
        201,
        Some("https://evil.example.invalid/storage/v1/upload/resumable/up"),
        None,
    );
    let client = hub_client(&fake);
    let error = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap_err();
    assert!(matches!(error, UploadError::Hub(HubError::Protocol(_))));
    // The creation response's Location is sensitive protocol metadata: the
    // refusal carries no URL material.
    assert!(!error.to_string().contains("evil.example.invalid"));
    drop(dir);
}

#[test]
fn an_outer_transport_failure_retries_with_a_fresh_exchange() {
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.fail_transport();
    // The reset_client() analogue drops the cached bearer between trials,
    // so the retry re-exchanges.
    exchange(&fake, "jwt-2");
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    fake.respond_tus(204, None, Some("10"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    assert_eq!(
        fake.requests
            .borrow()
            .iter()
            .filter(|request| request
                .url
                .path()
                .ends_with("/functions/v1/api-key-exchange"))
            .count(),
        2,
        "the retry re-exchanged after the bearer drop"
    );
    drop(dir);
}

#[test]
fn the_sidecar_is_written_owner_only() {
    let (dir, file, sidecar) = temp_file(10);
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    // Fail the creation response's successor so the sidecar survives: the
    // PATCH transport failure exhausts the per-chunk trials and the outer
    // trials.
    fake.respond_tus(
        201,
        Some("https://ofhuhcpkvzjlejydnvyd.storage.supabase.co/storage/v1/upload/resumable/up"),
        None,
    );
    for _ in 0..16 {
        fake.fail_transport();
    }
    let client = hub_client(&fake);
    let _ = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&sidecar).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600, "the sidecar is bearer-equivalent");
    }
    drop(dir);
}

#[test]
fn the_small_object_endpoint_sends_x_upsert_false_and_skips_conflicts() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(200, json!({"Key": "results/jobs/j-1/job.log"}));
    let client = hub_client(&fake);
    let outcome = upload_small_object(&client, "jobs/j-1/job.log", b"log-bytes").unwrap();
    assert_eq!(outcome, SmallUploadOutcome::Stored);
    let requests = fake.requests.borrow();
    let request = &requests[1];
    assert_eq!(
        request.url.path(),
        "/storage/v1/object/results/jobs/j-1/job.log"
    );
    assert_eq!(header(request, "x-upsert"), Some("false"));
    // The anonymous hub config's public package-service publishable key.
    assert_eq!(
        header(request, "apikey"),
        Some("sb_publishable_Z-vuQbpvpG-PStjbh4yE0Q_e-d3MTIH")
    );
    let content_type = header(request, "Content-Type").unwrap();
    assert!(content_type.starts_with("multipart/form-data; boundary="));
    let body = String::from_utf8_lossy(&request.body);
    assert!(
        !body.contains("cacheControl"),
        "the no-options call sends no cacheControl form field: {body}"
    );
    assert!(body.contains("name=\"file\"; filename=\"job.log\""));
    assert!(body.contains("Content-Type: text/plain;charset=UTF-8"));
    assert!(body.contains("log-bytes"));
    drop(requests);
}

#[test]
fn the_small_object_conflict_is_a_skip_only_for_already_exists() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(409, json!({"error": "The resource already exists"}));
    let client = hub_client(&fake);
    assert_eq!(
        upload_small_object(&client, "jobs/j-1/job.log", b"x").unwrap(),
        SmallUploadOutcome::AlreadyExists
    );
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond(409, json!({"error": "some other conflict"}));
    let client = hub_client(&fake);
    assert!(matches!(
        upload_small_object(&client, "jobs/j-1/job.log", b"x"),
        Err(UploadError::Hub(HubError::Http(409)))
    ));
}

#[test]
fn the_small_object_retries_transport_failures_four_times() {
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    for _ in 0..4 {
        fake.fail_transport();
    }
    let client = hub_client(&fake);
    assert!(matches!(
        upload_small_object(&client, "jobs/j-1/job.log", b"x"),
        Err(UploadError::Hub(HubError::Transport(_)))
    ));
    assert_eq!(fake.requests.borrow().len(), 1 + 4);
    assert_eq!(fake.delays.borrow().len(), 3);
}

#[test]
fn a_symlinked_sidecar_is_not_a_resume_target() {
    // A planted sidecar link is treated as absent (no-follow read), so the
    // upload creates fresh instead of HEADing an attacker-chosen URL.
    let (dir, file, sidecar) = temp_file(100);
    let victim = dir.path().join("victim.txt");
    std::fs::write(
        &victim,
        b"https://attacker.example/storage/v1/upload/resumable/evil",
    )
    .unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&victim, &sidecar).unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(201, Some("upload/resumable/new"), None);
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    let requests = fake.requests.borrow();
    assert_eq!(
        requests[1].method,
        reqwest::Method::POST,
        "no resume HEAD happens against the planted link"
    );
    assert_eq!(
        std::fs::read(&victim).unwrap(),
        b"https://attacker.example/storage/v1/upload/resumable/evil"
    );
}

#[test]
fn an_oversized_sidecar_is_not_a_resume_target() {
    let (_dir, file, sidecar) = temp_file(100);
    std::fs::write(&sidecar, "x".repeat(64 * 1024)).unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(201, Some("upload/resumable/new"), None);
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    let requests = fake.requests.borrow();
    assert_eq!(requests[1].method, reqwest::Method::POST);
}

#[test]
#[cfg(unix)]
fn a_planted_sidecar_symlink_is_discarded_not_followed() {
    // The sidecar lifecycle discards an unusable sidecar before creation
    // (the oracle's stale-sidecar rule): a planted link is unlinked — never
    // followed, never written through — and replaced with the real one.
    let (dir, file, sidecar) = temp_file(100);
    let victim = dir.path().join("victim.txt");
    std::fs::write(&victim, b"victim-bytes").unwrap();
    std::os::unix::fs::symlink(&victim, &sidecar).unwrap();
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(201, Some("upload/resumable/new"), None);
    fake.respond_tus(204, None, Some("100"));
    let client = hub_client(&fake);
    let outcome = upload_resumable(
        &client,
        &file,
        "trials/t/trial.tar.gz",
        "application/octet-stream",
        &sidecar,
    )
    .unwrap();
    assert_eq!(outcome, TusOutcome::Uploaded);
    assert_eq!(
        std::fs::read(&victim).unwrap(),
        b"victim-bytes",
        "the link's target is never written through"
    );
}

#[test]
fn the_small_object_sends_the_bare_cache_control_default() {
    // storage3's no-options call sends the DEFAULT_FILE_OPTIONS value
    // verbatim as a header and no cacheControl form field; the max-age=
    // rewrite and the form field fire only with an explicit file option.
    let fake = Fake::default();
    exchange(&fake, "jwt-1");
    fake.respond_tus(200, None, None);
    let client = hub_client(&fake);
    let outcome = upload_small_object(&client, "jobs/j/job.log", b"log line").unwrap();
    assert_eq!(outcome, SmallUploadOutcome::Stored);
    let requests = fake.requests.borrow();
    let request = requests.last().unwrap();
    assert_eq!(header(request, "cache-control"), Some("3600"));
    let body = String::from_utf8_lossy(&request.body);
    assert!(
        !body.contains("cacheControl"),
        "the no-options call sends no cacheControl form field: {body}"
    );
}
