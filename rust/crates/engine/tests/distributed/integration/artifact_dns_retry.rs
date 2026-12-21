// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! DNS-only retry coverage through the production pinned-TLS upload seam.

use crate::distributed_integration::artifact_fixture::{
    SecureServerFixture, secure_server_fixture, test_client, unreachable_test_client,
};
use aiperf_core::protocol::controller::ArtifactTlsIdentity;
use aiperf_engine::distributed::artifact_shipping::probe::{
    artifact_upload_timeout, post_done, send_request, ship_worker_group_artifacts,
};
use aiperf_engine::distributed::artifact_shipping::{ArtifactUploadServer, CHUNK_SIZE};
use bytes::Bytes;
use std::collections::HashSet;
use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[tokio::test]
async fn dns_failures_before_first_and_second_file_keep_exact_streaming_custody() {
    let temporary = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        temporary.path().join("landed"),
        HashSet::from(["profile_export.jsonl".into(), "outputs.json".into()]),
        1,
    )
    .await
    .unwrap();
    let client = test_client(&server, 0);
    let fixture = SecureServerFixture {
        _temporary: temporary,
        server,
        clients: vec![client],
    };
    let address = fixture.server.local_addr();
    let mut client = fixture.client(0).clone();
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    client.set_resolver(Arc::new(move |_| {
        let attempt = count.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if matches!(attempt, 0 | 2) {
                Err(io::Error::other("DNS transient canary-secret"))
            } else {
                Ok(vec![address])
            }
        })
    }));
    let source = tempfile::tempdir().unwrap();
    // Incompressible enough to exercise the bounded streaming producer.
    let mut state = 0x5eed_u64;
    let bytes: Vec<_> = (0..CHUNK_SIZE * 12)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect();
    for file in ["profile_export.jsonl", "outputs.json"] {
        std::fs::write(source.path().join(file), &bytes).unwrap();
    }
    ship_worker_group_artifacts(
        &client,
        0,
        source.path(),
        &["profile_export.jsonl".into(), "outputs.json".into()],
    )
    .await
    .unwrap();
    fixture
        .server
        .wait_for_worker_groups(std::iter::once(0), Duration::from_secs(1))
        .await
        .unwrap();
    for file in ["profile_export.jsonl", "outputs.json"] {
        assert_eq!(
            std::fs::read(
                fixture
                    ._temporary
                    .path()
                    .join("landed/worker-group-0")
                    .join(file)
            )
            .unwrap(),
            bytes
        );
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        5,
        "two failed resolutions, two files, one done"
    );
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn later_connections_do_not_reset_the_shipping_dns_recovery_budget() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::later_connections_do_not_reset_the_shipping_dns_recovery_budget"
        ),
        &[("AIPERF_DISTRIBUTED_ARTIFACT_UPLOAD_TIMEOUT", Some("2"))],
    ) {
        return;
    }
    let temporary = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        temporary.path().join("landed"),
        HashSet::from(["records.jsonl".into()]),
        1,
    )
    .await
    .unwrap();
    let address = server.local_addr();
    let mut client = test_client(&server, 0);
    // The 2 s budget is shared by the file and the done marker. Its DNS
    // accounting charges real elapsed time, and the upload is real loopback
    // TLS, so a paused clock cannot drive it safely. Count lookups instead.
    // Load only charges more time, never less, so a stall can't add a lookup.
    // It can remove one, so the margins favour the retry: a red run on correct
    // code costs more than an occasional missed regression.
    //
    // - Lookup 0 (file) fails after >= 300 ms, and its 25 ms backoff is
    //   charged too, so at most 1675 ms remains when lookup 1 (file retry)
    //   succeeds. Correct code fails only if those two steps stall by more
    //   than 1675 ms in total: the budget then runs out while the file is
    //   still shipping.
    // - Lookup 2 (done marker's initial lookup, exempt from the budget's
    //   lookup limit) returns no address after >= 1700 ms, which exhausts
    //   any budget of at most 1675 ms, so the done marker gets no retry.
    // - A done marker that got a fresh 2 s budget would hold up to 275 ms
    //   after lookup 2 and its backoff, and would make lookup 3. A stall of
    //   more than 275 ms in that step would hide the regression.
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    client.set_resolver(Arc::new(move |_| {
        let attempt = count.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if attempt == 0 {
                tokio::time::sleep(Duration::from_millis(300)).await;
                Err(io::Error::other("temporary DNS failure"))
            } else if attempt == 1 {
                Ok(vec![address])
            } else {
                tokio::time::sleep(Duration::from_millis(1700)).await;
                Ok(Vec::new())
            }
        })
    }));
    let source = tempfile::tempdir().unwrap();
    std::fs::write(source.path().join("records.jsonl"), b"exact artifact bytes").unwrap();
    let error = ship_worker_group_artifacts(&client, 0, source.path(), &["records.jsonl".into()])
        .await
        .unwrap_err();
    let error = format!("{error:#}");
    assert!(error.contains("DNS recovery budget exhausted"), "{error}");
    assert!(
        error.contains("posting artifact done"),
        "the file must upload and the done marker must be the connection that exhausts the budget: {error}"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        3,
        "done marker must retain the first file's spent DNS recovery budget: \
         file fail + file retry + one done lookup, no done retry"
    );
    assert!(
        !temporary
            .path()
            .join("landed/worker-group-0/records.jsonl")
            .exists(),
        "a file without DONE remains a private candidate"
    );
    assert_eq!(
        std::fs::read(
            server
                .candidate_dir_for_probe(0)
                .unwrap()
                .join("records.jsonl")
        )
        .unwrap(),
        b"exact artifact bytes"
    );
    assert!(
        server
            .wait_for_worker_groups(std::iter::once(0), Duration::from_millis(10))
            .await
            .is_err(),
        "failed DNS must not post done"
    );
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn healthy_upload_time_does_not_spend_dns_recovery_budget() {
    let temporary = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        temporary.path().join("landed"),
        HashSet::from(["records.jsonl".into()]),
        1,
    )
    .await
    .unwrap();
    let mut client = test_client(&server, 0);
    client.set_dns_recovery_budget(Duration::from_millis(20));
    let body = http_body_util::StreamBody::new(futures::stream::once(async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok::<_, io::Error>(hyper::body::Frame::data(Bytes::from_static(
            b"healthy slow upload",
        )))
    }));
    let request = client
        .request("POST", "/worker-group/0/artifact/records.jsonl", body)
        .unwrap();
    assert!(send_request(&client, request).await.unwrap().is_success());
    post_done(&client, 0).await.unwrap();
    server
        .wait_for_worker_groups(std::iter::once(0), Duration::from_secs(1))
        .await
        .unwrap();
    assert_eq!(
        std::fs::read(temporary.path().join("landed/worker-group-0/records.jsonl")).unwrap(),
        b"healthy slow upload"
    );
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn zero_and_maximal_recovery_budgets_allow_healthy_initial_lookup() {
    for duration in [Duration::ZERO, Duration::from_secs(u64::MAX)] {
        let fixture = secure_server_fixture(1).await;
        let mut client = fixture.client(0).clone();
        client.set_dns_recovery_budget(duration);
        post_done(&client, 0).await.unwrap();
        fixture.server.shutdown().await.unwrap();
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let mut client = unreachable_test_client();
    client.set_dns_recovery_budget(Duration::ZERO);
    client.set_resolver(Arc::new(move |_| {
        counted.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Err(io::Error::other("DNS failure")) })
    }));
    assert!(post_done(&client, 0).await.is_err());
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "zero permits no retry, not zero lookups"
    );
}

#[tokio::test]
async fn malformed_authority_and_tls_failure_never_retry_resolution() {
    let fixture = secure_server_fixture(1).await;
    let calls = Arc::new(AtomicUsize::new(0));
    let count = calls.clone();
    let address = fixture.server.local_addr();
    let mut client = unreachable_test_client(); // Untrusted pin, but real server address.
    client.set_resolver(Arc::new(move |_| {
        count.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Ok(vec![address]) })
    }));
    client.set_authority("bad-authority".into());
    assert!(post_done(&client, 0).await.is_err());
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    client.set_authority(address.to_string());
    assert!(format!("{:#}", post_done(&client, 0).await.unwrap_err()).contains("TLS handshake"));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    fixture.server.shutdown().await.unwrap();
}

#[test]
fn upload_dns_budget_uses_upload_override_not_collection_timeout() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::upload_dns_budget_uses_upload_override_not_collection_timeout"
        ),
        &[
            ("AIPERF_DISTRIBUTED_ARTIFACT_UPLOAD_TIMEOUT", Some("7")),
            ("AIPERF_DISTRIBUTED_COLLECT_TIMEOUT_SECS", Some("9999")),
        ],
    ) {
        return;
    }
    assert_eq!(artifact_upload_timeout(), Duration::from_secs(7));
}

#[tokio::test]
async fn cancelling_dns_wait_drops_request_body() {
    struct DropBody(Arc<AtomicUsize>);
    impl Drop for DropBody {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    impl hyper::body::Body for DropBody {
        type Data = Bytes;
        type Error = io::Error;
        fn poll_frame(
            self: std::pin::Pin<&mut Self>,
            _: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Result<hyper::body::Frame<Bytes>, io::Error>>> {
            panic!("unresolved body polled")
        }
    }
    let dropped = Arc::new(AtomicUsize::new(0));
    let mut client = unreachable_test_client();
    client.set_resolver(Arc::new(|_| Box::pin(std::future::pending())));
    let request = client
        .request("POST", "/unused", DropBody(dropped.clone()))
        .unwrap();
    assert!(
        tokio::time::timeout(
            Duration::from_millis(10),
            client.connect_and_send(request, "artifact")
        )
        .await
        .is_err()
    );
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
}
