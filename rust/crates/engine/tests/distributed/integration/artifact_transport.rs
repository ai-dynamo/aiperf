// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual TLS, artifact, dataset and lifecycle I/O proofs.

use crate::distributed_integration::artifact_fixture::{
    secure_server_fixture, test_client, unreachable_test_client, unregistered_secure_server_fixture,
};
use aiperf_core::protocol::controller::ArtifactTlsIdentity;
use aiperf_engine::distributed::artifact_shipping::probe::{
    ARTIFACT_TLS_SERVER_NAME, Bearer as ArtifactBearer, BlockingTasks as ArtifactBlockingTasks,
    Client as ArtifactChannelClient, Lifecycle as ArtifactUploadLifecycle, TLS_HANDSHAKE_TIMEOUT,
    TaskMonitor as TestTaskMonitor, bind_artifact_listener, fetch_dataset_manifest,
    fetch_dataset_to_file, part_path_for, reconstruct_shipped_dataset, ship_worker_group_artifacts,
    upload_one,
};
use aiperf_engine::distributed::artifact_shipping::{
    ArtifactUploadServer, CHUNK_SIZE, DatasetManifest, DatasetSource, shippable_relatives,
};
use anyhow::Result;
use axum::http::StatusCode;
use bytes::Bytes;
use rustls::pki_types::ServerName;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use tokio::sync::mpsc;
use tokio::task::JoinSet;
use tokio_rustls::TlsConnector;
use tokio_stream::StreamExt;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn address_bind_keeps_the_existing_large_pending_queue() {
    const PENDING_CONNECTIONS: usize = 192;
    let listener = bind_artifact_listener("127.0.0.1:0".parse().unwrap())
        .await
        .unwrap();
    let address = listener.local_addr().unwrap();
    let mut connections = JoinSet::new();
    for _ in 0..PENDING_CONNECTIONS {
        connections.spawn(async move {
            // A too-small backlog rejects excess connections immediately
            // (fast `ECONNREFUSED`), so this bound exists only to fail a
            // genuine hang, not to time-box a real handshake.
            tokio::time::timeout(
                std::time::Duration::from_secs(10),
                tokio::net::TcpStream::connect(address),
            )
            .await
        });
    }
    let mut connected = 0;
    while let Some(result) = connections.join_next().await {
        if matches!(result, Ok(Ok(Ok(_)))) {
            connected += 1;
        }
    }
    assert_eq!(
        connected, PENDING_CONNECTIONS,
        "address binding reduced the existing pending connection queue"
    );
}

#[tokio::test]
async fn concurrent_ephemeral_servers_publish_distinct_authenticated_ports() {
    let first = unregistered_secure_server_fixture(1).await;
    let second = unregistered_secure_server_fixture(1).await;
    assert_ne!(
        first.server.local_addr().port(),
        second.server.local_addr().port()
    );
    for fixture in [&first, &second] {
        let config = serde_json::to_value(fixture.registrar.server_config()).unwrap();
        assert_eq!(config["listen_port"], fixture.server.local_addr().port());
        let client = test_client(&fixture.server, 0);
        assert_eq!(
            fetch_status(&client, "/dataset-manifest").await,
            StatusCode::NOT_FOUND
        );
        assert_eq!(
            fetch_status_without_authorization(&client, "/dataset-manifest").await,
            StatusCode::UNAUTHORIZED
        );
    }
    first.server.shutdown().await.unwrap();
    second.server.shutdown().await.unwrap();
}

#[tokio::test]
async fn artifact_wildcard_matches_hub_ipv6_policy_with_pinned_tls() {
    let hub = aiperf_engine::distributed::artifact_shipping::probe::bind_artifact_listener(
        "0.0.0.0:0".parse().unwrap(),
    )
    .await
    .unwrap();
    let bound = hub.local_addr().unwrap();
    if !bound.is_ipv6() || std::net::TcpListener::bind("[::1]:0").is_err() {
        eprintln!("SKIP IPv6 TLS witness: wildcard policy or host has no IPv6 loopback (not PASS)");
        return;
    }
    let temporary = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start_with_dataset_plan_on_listener(
        ArtifactTlsIdentity::generate().unwrap(),
        hub,
        temporary.path().join("landing"),
        HashSet::new(),
        HashMap::new(),
        None,
        HashMap::new(),
        1,
    )
    .await
    .unwrap();
    let registrar = server.registrar_for_probe();
    let bearer = ArtifactBearer::from_test_bytes([31; 32]);
    registrar
        .prepare(0, bearer.digest_bytes())
        .unwrap()
        .commit();
    let client = ArtifactChannelClient::new(
        format!("[::1]:{}", bound.port()),
        registrar.server_config(),
        bearer,
    )
    .unwrap();
    assert_eq!(
        fetch_status(&client, "/dataset-manifest").await,
        StatusCode::NOT_FOUND
    );
    assert_eq!(
        fetch_status_without_authorization(&client, "/dataset-manifest").await,
        StatusCode::UNAUTHORIZED
    );
    server.shutdown().await.unwrap();
}

async fn fetch_status(client: &ArtifactChannelClient, path: &str) -> StatusCode {
    use http_body_util::{BodyExt, Empty};

    let request = client.request("GET", path, Empty::<Bytes>::new()).unwrap();
    let response = client.connect_and_send(request, "test").await.unwrap();
    let status = response.status();
    let _ = response.into_body().collect().await;
    status
}

async fn fetch_status_without_authorization(
    client: &ArtifactChannelClient,
    path: &str,
) -> StatusCode {
    use http_body_util::{BodyExt, Empty};

    let request = hyper::Request::builder()
        .method("GET")
        .uri(path)
        .header(hyper::header::HOST, client.authority())
        .body(Empty::<Bytes>::new())
        .unwrap();
    let response = client.connect_and_send(request, "test").await.unwrap();
    let status = response.status();
    let _ = response.into_body().collect().await;
    status
}

async fn post_done_status(
    client: &ArtifactChannelClient,
    worker_group_id: u32,
) -> Result<StatusCode> {
    use http_body_util::{BodyExt, Empty};

    let request = client.request(
        "POST",
        &format!("/worker-group/{worker_group_id}/done"),
        Empty::<Bytes>::new(),
    )?;
    let response = client.connect_and_send(request, "test").await?;
    let status = response.status();
    let _ = response.into_body().collect().await;
    Ok(status)
}

async fn assert_plain_http_cannot_read_manifest(address: SocketAddr) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut stream = tokio::net::TcpStream::connect(address).await.unwrap();
    stream
        .write_all(b"GET /dataset-manifest HTTP/1.1\r\nHost: test\r\n\r\n")
        .await
        .unwrap();
    let mut bytes = Vec::new();
    let _ = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        stream.read_to_end(&mut bytes),
    )
    .await;
    assert!(!bytes.windows(12).any(|window| window == b"HTTP/1.1 200"));
    assert!(!bytes.windows(8).any(|window| window == b"manifest"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn artifact_channel_rejects_plaintext_and_missing_credentials() {
    let fixture = secure_server_fixture(2).await;
    assert_plain_http_cannot_read_manifest(fixture.server.local_addr()).await;
    assert_eq!(
        fetch_status_without_authorization(fixture.client(0), "/dataset/does-not-exist").await,
        StatusCode::UNAUTHORIZED,
    );
    assert_eq!(
        fetch_status(fixture.client(0), "/dataset/does-not-exist").await,
        StatusCode::NOT_FOUND,
    );
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stalled_tls_handshake_does_not_serialize_authenticated_transfers() {
    let fixture = secure_server_fixture(1).await;
    let stalled = tokio::net::TcpStream::connect(fixture.server.local_addr())
        .await
        .expect("connect stalled TCP client");
    tokio::time::sleep(std::time::Duration::from_millis(25)).await;

    let status = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        fetch_status(fixture.client(0), "/dataset/does-not-exist"),
    )
    .await
    .expect("stalled TLS handshake must not block an authenticated transfer");
    assert_eq!(status, StatusCode::NOT_FOUND);

    tokio::time::sleep(TLS_HANDSHAKE_TIMEOUT + std::time::Duration::from_millis(25)).await;
    drop(stalled);
    assert_eq!(
        fetch_status(fixture.client(0), "/dataset/does-not-exist").await,
        StatusCode::NOT_FOUND
    );
    fixture.server.shutdown().await.unwrap();
}

mod artifact_upload_server {
    use super::*;
    use http_body_util::{BodyExt, Empty};

    #[tokio::test]
    async fn blocking_supervisor_join_clears_a_failed_handle() {
        let monitor = TestTaskMonitor::new();
        let mut tasks = ArtifactBlockingTasks::start(monitor);
        tasks
            .task()
            .expect("blocking supervisor must have a join handle")
            .abort();

        assert!(tasks.join().await.is_err());
        assert!(
            tasks.join().await.is_ok(),
            "a completed failed handle must not be polled a second time"
        );
    }

    #[tokio::test]
    async fn lifecycle_retains_early_supervisor_failure_across_cancelled_join() {
        let application_task = tokio::spawn(std::future::pending::<()>());
        application_task.abort();
        let admission_task = tokio::spawn(std::future::pending::<()>());
        let mut lifecycle = ArtifactUploadLifecycle::from_tasks(
            application_task,
            admission_task,
            TestTaskMonitor::new(),
        );

        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(25), lifecycle.join())
                .await
                .is_err(),
            "the later stalled supervisor must cancel the join after the application error"
        );
        assert!(lifecycle.has_application_error());

        lifecycle
            .admission_task()
            .expect("stalled admission handle must remain owned")
            .abort();
        let error = lifecycle
            .join()
            .await
            .expect_err("the earlier application failure must not be lost");
        assert!(error.to_string().contains("artifact upload server"));
    }

    #[tokio::test]
    async fn monitor_reserves_server_work_before_spawned_tasks_run() {
        let server = secure_server_fixture(1).await.server;
        let monitor = server.task_monitor_for_probe();

        assert!(
            tokio::time::timeout(
                std::time::Duration::from_millis(25),
                monitor.wait_for_idle()
            )
            .await
            .is_err(),
            "server ownership must be visible before its spawned supervisors first poll"
        );

        server.shutdown().await.unwrap();
        monitor.wait_for_idle().await;
    }

    #[tokio::test]
    async fn failed_bind_returns_before_artifact_supervisors_start() {
        let temporary = tempfile::tempdir().unwrap();
        let held = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let result = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            held.local_addr().unwrap(),
            temporary.path().to_path_buf(),
            HashSet::new(),
            1,
        )
        .await;
        let Err(error) = result else {
            panic!("an already-bound address must fail before lifecycle startup");
        };
        assert!(error.to_string().contains("binding artifact upload server"));
    }

    #[tokio::test]
    async fn shutdown_is_bounded_with_a_stalled_tls_client() {
        let server = secure_server_fixture(1).await.server;
        let _stalled = tokio::net::TcpStream::connect(server.local_addr())
            .await
            .unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(2), server.shutdown())
            .await
            .expect("shutdown must finish within its deadline")
            .expect("shutdown must reap the server tasks");
    }

    #[tokio::test]
    async fn shutdown_is_bounded_with_an_idle_hyper_client() {
        let fixture = secure_server_fixture(1).await;
        let client = fixture.client(0);
        let stream = tokio::net::TcpStream::connect(fixture.server.local_addr())
            .await
            .unwrap();
        let server_name = ServerName::try_from(ARTIFACT_TLS_SERVER_NAME.to_owned()).unwrap();
        let stream = TlsConnector::from(client.tls().clone())
            .connect(server_name, stream)
            .await
            .unwrap();
        let (mut sender, connection) =
            hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
                .await
                .unwrap();
        let connection = tokio::spawn(async move {
            let _ = connection.await;
        });
        let request = client
            .request("GET", "/dataset/does-not-exist", Empty::<Bytes>::new())
            .unwrap();
        let response = sender.send_request(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        let _ = response.into_body().collect().await.unwrap();

        tokio::time::timeout(std::time::Duration::from_secs(2), fixture.server.shutdown())
            .await
            .expect("shutdown must finish within its deadline")
            .expect("shutdown must reap the server tasks");

        drop(sender);
        connection.abort();
    }

    /// The inode of the LISTEN row for `address` in `/proc/net/tcp`
    /// (loopback IPv4 only; the fixture binds 127.0.0.1 explicitly).
    #[cfg(target_os = "linux")]
    fn listen_socket_inode(address: &std::net::SocketAddr) -> std::io::Result<u64> {
        let local = format!("0100007F:{:04X}", address.port());
        for line in std::fs::read_to_string("/proc/net/tcp")?.lines().skip(1) {
            let fields: Vec<&str> = line.split_whitespace().collect();
            if fields.len() > 9 && fields[1] == local && fields[3] == "0A" {
                return fields[9]
                    .parse::<u64>()
                    .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error));
            }
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            format!("no LISTEN row for {address} in /proc/net/tcp"),
        ))
    }

    /// Whether any fd in THIS process still references the socket `inode`.
    /// Spawned children hold inherited fds in their own fd tables, so this
    /// is immune to the cross-test fd-inheritance mechanism.
    #[cfg(target_os = "linux")]
    fn self_fd_references_socket(inode: u64) -> bool {
        let needle = std::path::PathBuf::from(format!("socket:[{inode}]"));
        std::fs::read_dir("/proc/self/fd")
            .into_iter()
            .flatten()
            .filter_map(std::result::Result::ok)
            .any(|entry| {
                std::fs::read_link(entry.path())
                    .map(|target| target == needle)
                    .unwrap_or(false)
            })
    }

    #[tokio::test]
    async fn drop_refuses_connections_after_reaping_tls_tasks() {
        let fixture = secure_server_fixture(1).await;
        let connector = TlsConnector::from(fixture.client(0).tls().clone());
        let server = fixture.server;
        let task_monitor = server.task_monitor_for_probe();
        let address = server.local_addr();
        let stalled = tokio::net::TcpStream::connect(address).await.unwrap();
        task_monitor.wait_for_at_least(2).await;
        #[cfg(target_os = "linux")]
        let listener_inode = listen_socket_inode(&address)
            .expect("the fixture listener must appear in /proc/net/tcp before the drop");

        drop(server);

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            task_monitor.wait_for_idle(),
        )
        .await
        .expect("Drop must reap TLS supervisor and handshake tasks");
        // A completed TCP connect to the dropped server's address does not
        // prove the server survived: when a concurrently running
        // sibling test spawns a child process, fork copies every fd in this
        // process — CLOEXEC ones included — and the child holds them until
        // its execve. During that window the dropped server's socket still
        // has a live reference, so the kernel keeps answering SYNs into its
        // accept queue even though no task accepts them. What must be gone
        // is THIS server's service: the fixture's per-instance certificate
        // is the client's only trust anchor, so a completed TLS handshake
        // proves the original server survived. A lingering but unaccepted
        // socket, a rebound or non-TLS listener, a refused connection, and
        // a handshake that never answers all satisfy the assertion.
        let server_name = ServerName::try_from(ARTIFACT_TLS_SERVER_NAME.to_owned()).unwrap();
        let refused = match tokio::net::TcpStream::connect(address).await {
            Err(_) => true,
            Ok(stream) => !matches!(
                tokio::time::timeout(
                    std::time::Duration::from_secs(2),
                    connector.connect(server_name, stream),
                )
                .await,
                Ok(Ok(_))
            ),
        };
        assert!(
            refused,
            "a TLS peer on {address} still authenticates with the dropped server's identity"
        );
        // The identity assertion alone cannot see an in-process listener fd
        // leaked with no service behind it: the kernel answers the connect
        // from the leaked socket's backlog, nobody accepts, and the
        // handshake just times out. Require that no fd in THIS process
        // references the listener's inode; inherited fds live in the
        // children's own fd tables, so this cannot trip on the mechanism
        // above.
        #[cfg(target_os = "linux")]
        assert!(
            !self_fd_references_socket(listener_inode),
            "the dropped listener socket (inode {listener_inode}) is still referenced by an in-process fd"
        );
        drop(stalled);
    }

    /// The mechanism driven deterministically: a child spawned
    /// with the listener fd's CLOEXEC flag cleared keeps its inherited
    /// copy past execve, so after the drop the kernel still answers
    /// connects from the otherwise-dead socket — while no task accepts
    /// them. The connect must succeed, and the TLS handshake with the
    /// dropped server's identity must never complete.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn drop_refusal_holds_while_children_inherit_the_listener_fd() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::drop_refusal_holds_while_children_inherit_the_listener_fd"
            ),
            &[],
        ) {
            return;
        }
        let fixture = secure_server_fixture(1).await;
        let connector = TlsConnector::from(fixture.client(0).tls().clone());
        let server = fixture.server;
        let task_monitor = server.task_monitor_for_probe();
        let address = server.local_addr();
        let stalled = tokio::net::TcpStream::connect(address).await.unwrap();
        task_monitor.wait_for_at_least(2).await;
        let listener_inode = listen_socket_inode(&address)
            .expect("the fixture listener must appear in /proc/net/tcp before the drop");

        // Find the supervisor's listener fd in this process and clear its
        // CLOEXEC flag so a spawned child keeps its inherited copy past
        // execve — the deterministic form of the transient pre-exec
        // inheritance that flakes the bare-port assertion under the suite.
        let needle = std::path::PathBuf::from(format!("socket:[{listener_inode}]"));
        let listener_fd = std::fs::read_dir("/proc/self/fd")
            .unwrap()
            .filter_map(std::result::Result::ok)
            .find(|entry| {
                std::fs::read_link(entry.path())
                    .map(|target| target == needle)
                    .unwrap_or(false)
            })
            .map(|entry| entry.file_name().to_string_lossy().parse::<i32>().unwrap())
            .expect("the listener fd must appear in /proc/self/fd before the drop");
        assert_eq!(
            unsafe { libc::fcntl(listener_fd, libc::F_SETFD, 0) },
            0,
            "clearing the listener fd's CLOEXEC flag"
        );
        let mut holder = std::process::Command::new("/bin/sleep")
            .arg("5")
            .spawn()
            .expect("spawning the fd-holder child");

        drop(server);

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            task_monitor.wait_for_idle(),
        )
        .await
        .expect("Drop must reap TLS supervisor and handshake tasks");
        // The child's inherited fd keeps the kernel socket answering
        // connects even though the server is fully reaped.
        let stream = tokio::net::TcpStream::connect(address)
            .await
            .expect("the inherited fd must keep the dropped server's socket answering connects");
        let server_name = ServerName::try_from(ARTIFACT_TLS_SERVER_NAME.to_owned()).unwrap();
        let refused = !matches!(
            tokio::time::timeout(
                std::time::Duration::from_millis(250),
                connector.connect(server_name, stream),
            )
            .await,
            Ok(Ok(_))
        );
        assert!(
            refused,
            "a TLS peer on {address} still authenticates with the dropped server's identity"
        );
        assert!(
            !self_fd_references_socket(listener_inode),
            "the dropped listener socket (inode {listener_inode}) is still referenced by an in-process fd"
        );
        holder.kill().expect("killing the fd-holder child");
        holder.wait().expect("reaping the fd-holder child");
        drop(stalled);
    }

    #[tokio::test]
    async fn shutdown_reaps_a_stalled_upload_connection() {
        use http_body_util::StreamBody;
        use hyper::body::Frame;
        use tokio_stream::wrappers::ReceiverStream;

        let temporary = tempfile::tempdir().unwrap();
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            temporary.path().join("landed"),
            HashSet::from(["records.jsonl".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let task_monitor = server.task_monitor_for_probe();
        let client = test_client(&server, 0);
        let (body_tx, body_rx) = mpsc::channel(1);
        let body = StreamBody::new(
            ReceiverStream::new(body_rx)
                .map(|bytes| Ok::<_, std::convert::Infallible>(Frame::data(bytes))),
        );
        let request = client
            .request("POST", "/worker-group/0/artifact/records.jsonl", body)
            .unwrap();
        let upload = tokio::spawn(async move { client.connect_and_send(request, "test").await });
        body_tx.send(Bytes::from_static(b"partial")).await.unwrap();
        task_monitor.wait_for_upload_writer().await;
        let final_path = temporary.path().join("landed/worker-group-0/records.jsonl");
        let candidate_path = server
            .candidate_dir_for_probe(0)
            .unwrap()
            .join("records.jsonl");
        let part_path = part_path_for(&candidate_path);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while !part_path.exists() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("upload handler must start its writer before shutdown");

        server.shutdown().await.unwrap();

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            task_monitor.wait_for_idle(),
        )
        .await
        .expect("shutdown must reap the stalled upload connection");
        assert!(upload.await.unwrap().is_err());
        assert!(!final_path.exists());
        assert!(!candidate_path.exists());
        assert!(
            !part_path.exists(),
            "shutdown must remove generation staging"
        );
    }

    #[tokio::test]
    async fn cancelled_shutdown_rehomes_the_stalled_upload_writer() {
        use http_body_util::StreamBody;
        use hyper::body::Frame;
        use tokio_stream::wrappers::ReceiverStream;

        let temporary = tempfile::tempdir().unwrap();
        let server = ArtifactUploadServer::start(
            ArtifactTlsIdentity::generate().unwrap(),
            "127.0.0.1:0".parse().unwrap(),
            temporary.path().join("landed"),
            HashSet::from(["records.jsonl".to_owned()]),
            1,
        )
        .await
        .unwrap();
        let task_monitor = server.task_monitor_for_probe();
        let client = test_client(&server, 0);
        let (body_tx, body_rx) = mpsc::channel(1);
        let body = StreamBody::new(
            ReceiverStream::new(body_rx)
                .map(|bytes| Ok::<_, std::convert::Infallible>(Frame::data(bytes))),
        );
        let request = client
            .request("POST", "/worker-group/0/artifact/records.jsonl", body)
            .unwrap();
        let upload = tokio::spawn(async move { client.connect_and_send(request, "test").await });
        body_tx.send(Bytes::from_static(b"partial")).await.unwrap();
        task_monitor.wait_for_upload_writer().await;
        let candidate = server
            .candidate_dir_for_probe(0)
            .unwrap()
            .join("records.jsonl");

        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(25), server.shutdown(),)
                .await
                .is_err()
        );

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            task_monitor.wait_for_idle(),
        )
        .await
        .expect("cancelling shutdown must rehome and reap every live task");
        assert!(upload.await.unwrap().is_err());
        assert!(!candidate.exists());
        assert!(
            !part_path_for(&candidate).exists(),
            "reaped writer must clean generation staging"
        );
        assert!(
            !temporary
                .path()
                .join("landed/worker-group-0/records.jsonl")
                .exists(),
            "a reaped incomplete upload must not be published"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn drop_reaps_tasks_outside_the_entered_runtime() {
        let server = secure_server_fixture(1).await.server;
        let task_monitor = server.task_monitor_for_probe();
        let address = server.local_addr();
        let stalled = tokio::net::TcpStream::connect(address).await.unwrap();
        task_monitor.wait_for_at_least(2).await;

        std::thread::spawn(move || drop(server)).join().unwrap();

        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            task_monitor.wait_for_idle(),
        )
        .await
        .expect("Drop must use the origin runtime to reap its tasks");
        drop(stalled);
    }

    #[test]
    fn drop_after_origin_runtime_closes_does_not_recursively_reap() {
        let temporary = tempfile::tempdir().unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let server = runtime.block_on(async {
            ArtifactUploadServer::start(
                ArtifactTlsIdentity::generate().unwrap(),
                "127.0.0.1:0".parse().unwrap(),
                temporary.path().to_path_buf(),
                HashSet::new(),
                1,
            )
            .await
            .unwrap()
        });
        runtime.shutdown_background();

        drop(server);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn artifact_channel_binds_credentials_to_worker_group_routes() {
    let fixture = secure_server_fixture(2).await;
    let worker_group_zero = fixture.client(0);
    assert_eq!(
        post_done_status(worker_group_zero, 1).await.unwrap(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        post_done_status(worker_group_zero, 0).await.unwrap(),
        StatusCode::OK
    );
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test]
async fn artifact_channel_registrar_binds_each_digest_once() {
    let fixture = unregistered_secure_server_fixture(2).await;
    let digest_zero = ArtifactBearer::from_test_bytes([0x11; 32]).digest_bytes();
    let digest_one = ArtifactBearer::from_test_bytes([0x22; 32]).digest_bytes();
    fixture.registrar.prepare(0, digest_zero).unwrap().commit();
    assert!(fixture.registrar.prepare(0, digest_zero).is_err());
    assert!(fixture.registrar.prepare(0, digest_one).is_err());
    assert!(fixture.registrar.prepare(1, digest_zero).is_err());
    assert!(fixture.registrar.prepare(2, digest_one).is_err());
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test]
async fn artifact_registration_reservation_blocks_competing_worker_group() {
    let fixture = unregistered_secure_server_fixture(2).await;
    let bearer = ArtifactBearer::from_test_bytes([0x39; 32]);
    let owner = ArtifactChannelClient::new(
        fixture.server.local_addr().to_string(),
        fixture.registrar.server_config(),
        ArtifactBearer::from_test_bytes([0x39; 32]),
    )
    .unwrap();
    let plan = fixture.registrar.prepare(0, bearer.digest_bytes()).unwrap();

    assert!(fixture.registrar.prepare(1, bearer.digest_bytes()).is_err());
    assert_eq!(
        post_done_status(&owner, 0).await.unwrap(),
        StatusCode::UNAUTHORIZED
    );
    plan.commit();
    assert_eq!(post_done_status(&owner, 0).await.unwrap(), StatusCode::OK);
    assert_eq!(
        post_done_status(&owner, 1).await.unwrap(),
        StatusCode::UNAUTHORIZED
    );
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test]
async fn dropping_artifact_registration_reservation_allows_new_owner() {
    let fixture = unregistered_secure_server_fixture(2).await;
    let bearer = ArtifactBearer::from_test_bytes([0x3A; 32]);
    let new_owner = ArtifactChannelClient::new(
        fixture.server.local_addr().to_string(),
        fixture.registrar.server_config(),
        ArtifactBearer::from_test_bytes([0x3A; 32]),
    )
    .unwrap();
    let abandoned = fixture.registrar.prepare(0, bearer.digest_bytes()).unwrap();

    drop(abandoned);
    let replacement = fixture.registrar.prepare(1, bearer.digest_bytes()).unwrap();
    replacement.commit();

    assert_eq!(
        post_done_status(&new_owner, 0).await.unwrap(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        post_done_status(&new_owner, 1).await.unwrap(),
        StatusCode::OK
    );
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test]
async fn registration_transaction_artifact_plan_is_invisible_until_commit() {
    let fixture = unregistered_secure_server_fixture(1).await;
    let bearer = ArtifactBearer::from_test_bytes([0x31; 32]);
    let client = ArtifactChannelClient::new(
        fixture.server.local_addr().to_string(),
        fixture.registrar.server_config(),
        ArtifactBearer::from_test_bytes([0x31; 32]),
    )
    .unwrap();
    let plan = fixture.registrar.prepare(0, bearer.digest_bytes()).unwrap();

    assert_eq!(
        post_done_status(&client, 0).await.unwrap(),
        StatusCode::UNAUTHORIZED
    );
    plan.commit();
    assert_eq!(post_done_status(&client, 0).await.unwrap(), StatusCode::OK);
    fixture.server.shutdown().await.unwrap();
}

#[tokio::test]
async fn failed_artifact_compressor_never_completes_the_upload() {
    let temporary = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        temporary.path().join("landed"),
        HashSet::from(["records.jsonl".to_owned()]),
        1,
    )
    .await
    .unwrap();
    let task_monitor = server.task_monitor_for_probe();
    let missing = temporary.path().join("missing-records.jsonl");
    let result = upload_one(&test_client(&server, 0), 0, "records.jsonl", &missing).await;

    let candidate = server
        .candidate_dir_for_probe(0)
        .unwrap()
        .join("records.jsonl");
    assert!(result.is_err(), "a failed compressor must fail the upload");
    server.shutdown().await.unwrap();
    task_monitor.wait_for_idle().await;
    assert!(!candidate.exists());
    assert!(
        !part_path_for(&candidate).exists(),
        "producer failure must clean candidate staging"
    );
    assert!(
        !temporary
            .path()
            .join("landed/worker-group-0/records.jsonl")
            .exists(),
        "producer failure must not become a successful atomic rename"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn wait_for_worker_groups_returns_when_completed_before_waiter_registers() {
    use std::time::{Duration, Instant};

    let root = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        root.path().to_path_buf(),
        HashSet::new(),
        3,
    )
    .await
    .unwrap();

    let worker_group_count = 3u32;
    server.done_for_probe().send_modify(|done| {
        for id in 0..worker_group_count {
            done.insert(id);
        }
    });

    let start = Instant::now();
    server
        .wait_for_worker_groups(0..worker_group_count, Duration::from_secs(30))
        .await
        .expect(
            "barrier must release when all worker groups completed before the waiter registered",
        );
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "wait_for_worker_groups returned after {:?}, i.e. blocked on a lost wakeup",
        start.elapsed()
    );

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn wait_for_worker_groups_times_out_and_names_missing_worker_groups() {
    use std::time::Duration;

    let root = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        root.path().to_path_buf(),
        HashSet::new(),
        3,
    )
    .await
    .unwrap();

    server.done_for_probe().send_modify(|done| {
        done.insert(0);
        done.insert(1);
    });

    let error = server
        .wait_for_worker_groups(0..3, Duration::from_millis(200))
        .await
        .expect_err("barrier must time out when a worker group never signals done");
    let message = error.to_string();
    assert!(
        message.contains("2 of 3") && message.contains('2'),
        "timeout error should report progress and the missing worker group: {message}"
    );

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unexpected_done_does_not_satisfy_the_surviving_roster() {
    use std::time::Duration;

    let root = tempfile::tempdir().unwrap();
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        root.path().to_path_buf(),
        HashSet::new(),
        3,
    )
    .await
    .unwrap();
    server.done_for_probe().send_modify(|done| {
        done.insert(2);
    });

    let error = server
        .wait_for_worker_groups([0, 1], Duration::from_millis(50))
        .await
        .expect_err("an evicted uploader cannot stand in for surviving workers");
    let message = error.to_string();
    assert!(message.contains("with 0 of 2"), "{message}");
    assert!(
        message.contains("missing worker groups: [0, 1]"),
        "{message}"
    );
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn in_process_ship_then_concat_matches_batch_over_union() {
    use aiperf_core::protocol::protocol_dto::ArtifactSpec;
    use aiperf_engine::capture::shard_artifacts::concatenate_worker_group_artifacts;

    let root = tempfile::tempdir().unwrap();
    let worker_group_count = 2u32;
    let source_root = root.path().join("sources");
    let records_rel = "profile_export.jsonl";
    let inputs_rel = "inputs.json";
    let source_dirs: Vec<PathBuf> = (0..worker_group_count)
        .map(|id| source_root.join(format!("worker-group-{id}")))
        .collect();
    for (id, dir) in source_dirs.iter().enumerate() {
        std::fs::create_dir_all(dir).unwrap();
        let mut records = std::fs::File::create(dir.join(records_rel)).unwrap();
        for row in 0..2000 {
            writeln!(
                records,
                "{{\"worker_group\":{id},\"row\":{row},\"pad\":\"{}\"}}",
                "x".repeat(40)
            )
            .unwrap();
        }
        std::fs::write(
            dir.join(inputs_rel),
            b"{\"schema\":\"inputs\",\"data\":[1,2,3]}",
        )
        .unwrap();
    }

    let artifacts = ArtifactSpec {
        records_path: Some(PathBuf::from(records_rel)),
        raw_path: None,
        records_csv_path: None,
        records_parquet_path: None,
        outputs_path: None,
        inputs_path: Some(PathBuf::from(inputs_rel)),
        trace: false,
        dataset_analysis_path: None,
        ..Default::default()
    };
    let relatives = shippable_relatives(&artifacts);
    let allowed: HashSet<String> = relatives.iter().cloned().collect();
    let controller_root = root.path().join("controller-temp");
    std::fs::create_dir_all(&controller_root).unwrap();

    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        controller_root.clone(),
        allowed,
        worker_group_count,
    )
    .await
    .unwrap();
    for (id, dir) in source_dirs.iter().enumerate() {
        let client = test_client(&server, id as u32);
        ship_worker_group_artifacts(&client, id as u32, dir, &relatives)
            .await
            .unwrap();
    }
    server
        .wait_for_worker_groups(0..worker_group_count, std::time::Duration::from_secs(10))
        .await
        .unwrap();

    for (id, src_dir) in source_dirs.iter().enumerate() {
        let landed_dir = controller_root.join(format!("worker-group-{id}"));
        for rel in [records_rel, inputs_rel] {
            assert_eq!(
                std::fs::read(landed_dir.join(rel)).unwrap(),
                std::fs::read(src_dir.join(rel)).unwrap(),
                "worker group {id} {rel} landed byte-identical"
            );
            assert!(
                !part_path_for(&landed_dir.join(rel)).exists(),
                "no lingering .part for worker group {id} {rel}"
            );
        }
    }

    let controller_dirs: Vec<PathBuf> = (0..worker_group_count)
        .map(|id| controller_root.join(format!("worker-group-{id}")))
        .collect();
    let merged_from_uploaded = root.path().join("merged-uploaded");
    std::fs::create_dir_all(&merged_from_uploaded).unwrap();
    concatenate_worker_group_artifacts(&controller_dirs, &merged_from_uploaded, &artifacts)
        .unwrap();

    let merged_from_source = root.path().join("merged-source");
    std::fs::create_dir_all(&merged_from_source).unwrap();
    concatenate_worker_group_artifacts(&source_dirs, &merged_from_source, &artifacts).unwrap();

    let line_set = |path: &Path| -> std::collections::BTreeMap<String, usize> {
        let mut set = std::collections::BTreeMap::new();
        let text = std::fs::read_to_string(path).unwrap();
        for line in text.lines() {
            *set.entry(line.to_owned()).or_insert(0) += 1;
        }
        set
    };
    assert_eq!(
        line_set(&merged_from_uploaded.join(records_rel)),
        line_set(&merged_from_source.join(records_rel)),
        "merged-from-uploaded records line SET == batch over source union"
    );
    assert_eq!(
        std::fs::read_to_string(merged_from_uploaded.join(records_rel))
            .unwrap()
            .lines()
            .count(),
        4000,
    );

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manifest_directory_reconstructs_identical_tree() {
    let dir = tempfile::tempdir().unwrap();
    let src_dir = dir.path().join("shards");
    std::fs::create_dir_all(&src_dir).unwrap();
    let mut datasets = HashMap::new();
    let mut names = Vec::new();
    for shard in ["a.json", "b.json"] {
        let path = src_dir.join(shard);
        let mut file = std::fs::File::create(&path).unwrap();
        for row in 0..2000 {
            writeln!(
                file,
                "{{\"shard\":\"{shard}\",\"row\":{row},\"pad\":\"{}\"}}",
                "z".repeat(40)
            )
            .unwrap();
        }
        datasets.insert(shard.to_owned(), DatasetSource::Path(path));
        names.push(shard.to_owned());
    }
    let manifest = DatasetManifest {
        kind: "dir".to_owned(),
        base_name: "shards".to_owned(),
        files: names.clone(),
    };
    let server = ArtifactUploadServer::start_with_dataset_plan(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        dir.path().join("controller-temp"),
        HashSet::new(),
        datasets,
        Some(manifest.clone()),
        HashMap::new(),
        1,
    )
    .await
    .unwrap();
    let client = test_client(&server, 0);

    let fetched = fetch_dataset_manifest(&client).await.unwrap();
    assert_eq!(fetched, manifest, "manifest round-trips over HTTP");

    let worker_group_dir = dir.path().join("worker-group").join("dataset");
    let rewritten = reconstruct_shipped_dataset(&client, &fetched, &worker_group_dir)
        .await
        .unwrap();
    assert_eq!(
        rewritten, worker_group_dir,
        "dir kind points path at the reconstructed dir"
    );

    for shard in &names {
        assert_eq!(
            std::fs::read(worker_group_dir.join(shard)).unwrap(),
            std::fs::read(src_dir.join(shard)).unwrap(),
            "shard {shard} landed byte-identical"
        );
    }
    let mut landed: Vec<String> = std::fs::read_dir(&worker_group_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_str().unwrap().to_owned())
        .collect();
    landed.sort();
    assert_eq!(landed, names, "reconstructed dir == shipped set");

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manifest_prefix_points_path_at_stem_beside_shards() {
    let dir = tempfile::tempdir().unwrap();
    let src_dir = dir.path().join("src");
    std::fs::create_dir_all(&src_dir).unwrap();
    let mut datasets = HashMap::new();
    let shard_names = ["trace.000000.jsonl.gz", "trace.000001.jsonl.gz"];
    for shard in shard_names {
        let path = src_dir.join(shard);
        std::fs::write(&path, format!("{shard}\n")).unwrap();
        datasets.insert(shard.to_owned(), DatasetSource::Path(path));
    }
    let manifest = DatasetManifest {
        kind: "prefix".to_owned(),
        base_name: "trace.jsonl.gz".to_owned(),
        files: shard_names.iter().map(|s| s.to_string()).collect(),
    };
    let server = ArtifactUploadServer::start_with_dataset_plan(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        dir.path().join("controller-temp"),
        HashSet::new(),
        datasets,
        Some(manifest.clone()),
        HashMap::new(),
        1,
    )
    .await
    .unwrap();
    let client = test_client(&server, 0);
    let worker_group_dir = dir.path().join("worker-group").join("dataset");
    let rewritten = reconstruct_shipped_dataset(&client, &manifest, &worker_group_dir)
        .await
        .unwrap();
    assert_eq!(
        rewritten,
        worker_group_dir.join("trace.jsonl.gz"),
        "prefix kind points path at the stem beside the shards"
    );
    for shard in shard_names {
        assert!(
            worker_group_dir.join(shard).is_file(),
            "shard {shard} landed"
        );
    }
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn manifest_reconstructs_nested_replay_assets_without_flattening() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source");
    let recording = source.join("recordings/trace.json");
    let asset = source.join("benchmark/pinchbench/assets/input.txt");
    std::fs::create_dir_all(recording.parent().unwrap()).unwrap();
    std::fs::create_dir_all(asset.parent().unwrap()).unwrap();
    std::fs::write(&recording, b"recording").unwrap();
    std::fs::write(&asset, b"workspace asset").unwrap();
    let datasets = HashMap::from([
        (
            "recordings/trace.json".to_owned(),
            DatasetSource::Path(recording),
        ),
        (
            "benchmark/pinchbench/assets/input.txt".to_owned(),
            DatasetSource::Path(asset),
        ),
    ]);
    let manifest = DatasetManifest {
        kind: "replay_root".to_owned(),
        base_name: "recordings/trace.json".to_owned(),
        files: vec![
            "recordings/trace.json".to_owned(),
            "benchmark/pinchbench/assets/input.txt".to_owned(),
        ],
    };
    let server = ArtifactUploadServer::start_with_dataset_plan(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        dir.path().join("controller-temp"),
        HashSet::new(),
        datasets,
        Some(manifest.clone()),
        HashMap::new(),
        1,
    )
    .await
    .unwrap();
    let landed = dir.path().join("landed");
    let client = test_client(&server, 0);
    let rewritten = reconstruct_shipped_dataset(&client, &manifest, &landed)
        .await
        .unwrap();

    assert_eq!(rewritten, landed.join("recordings/trace.json"));
    assert_eq!(
        std::fs::read(landed.join("benchmark/pinchbench/assets/input.txt")).unwrap(),
        b"workspace asset"
    );
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn agent_session_exact_set_reconstructs_only_nested_discovered_sources() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("source");
    let selected = source.join("selected");
    let main = selected.join("main.jsonl");
    let subagent = selected.join("main/subagents/agent-aaa.jsonl");
    for (path, bytes) in [
        (
            &main,
            b"{\"sessionId\":\"main\",\"parentUuid\":null}\n".as_slice(),
        ),
        (
            &subagent,
            b"{\"sessionId\":\"subagent\",\"parentUuid\":null}\n".as_slice(),
        ),
    ] {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }
    let manifest = DatasetManifest {
        kind: "agent_session_set".to_owned(),
        base_name: "selected".to_owned(),
        files: vec![
            "selected/main.jsonl".to_owned(),
            "selected/main/subagents/agent-aaa.jsonl".to_owned(),
        ],
    };
    let server = ArtifactUploadServer::start_with_dataset_plan(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        dir.path().join("controller-temp"),
        HashSet::new(),
        HashMap::from([
            (
                "selected/main.jsonl".to_owned(),
                DatasetSource::Path(main.clone()),
            ),
            (
                "selected/main/subagents/agent-aaa.jsonl".to_owned(),
                DatasetSource::Path(subagent.clone()),
            ),
        ]),
        Some(manifest.clone()),
        HashMap::new(),
        1,
    )
    .await
    .unwrap();
    let landed = dir.path().join("landed");
    let client = test_client(&server, 0);
    let rewritten = reconstruct_shipped_dataset(&client, &manifest, &landed)
        .await
        .unwrap();

    assert_eq!(rewritten, landed.join("selected"));
    assert!(!landed.join("secret.jsonl").exists());
    let source_read_set =
        aiperf_workloads::graph::recorded_agent::discover_imported_agent_read_set(
            &selected,
            Some(&source),
            aiperf_core::config::model::dataset::RecordedAgentSourceFormat::ClaudeCode,
            Some(true),
        )
        .unwrap();
    let rediscovered = aiperf_workloads::graph::recorded_agent::discover_imported_agent_read_set(
        &rewritten,
        Some(&landed),
        aiperf_core::config::model::dataset::RecordedAgentSourceFormat::ClaudeCode,
        Some(true),
    )
    .unwrap();
    let read_set_bytes =
        |read_set: aiperf_workloads::graph::recorded_agent::ImportedAgentReadSet| {
            read_set
                .files
                .into_iter()
                .map(|file| (file.relative_path, std::fs::read(file.path).unwrap()))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
    assert_eq!(
        read_set_bytes(rediscovered),
        read_set_bytes(source_read_set),
        "the landed selected directory must rediscover the exact complete session set"
    );
    server.shutdown().await.unwrap();
}

#[tokio::test]
async fn agent_session_exact_set_rejects_duplicate_paths_before_fetching() {
    let dest = tempfile::tempdir().unwrap();
    let manifest = DatasetManifest {
        kind: "agent_session_set".to_owned(),
        base_name: "main.jsonl".to_owned(),
        files: vec!["main.jsonl".to_owned(), "main.jsonl".to_owned()],
    };
    let client = unreachable_test_client();
    let error = reconstruct_shipped_dataset(&client, &manifest, dest.path())
        .await
        .expect_err("a duplicate must reject before attempting the unreachable server");
    assert!(
        format!("{error:#}").contains("duplicate dataset manifest path \"main.jsonl\""),
        "duplicate rejection must win over an unreachable fetch: {error:#}"
    );
}

#[tokio::test]
async fn agent_session_exact_set_rejects_traversal_paths() {
    let dest = tempfile::tempdir().unwrap();
    let manifest = DatasetManifest {
        kind: "agent_session_set".to_owned(),
        base_name: "main.jsonl".to_owned(),
        files: vec!["../secret.jsonl".to_owned()],
    };
    assert!(
        reconstruct_shipped_dataset(&unreachable_test_client(), &manifest, dest.path(),)
            .await
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn server_rejects_unallowed_upload() {
    let root = tempfile::tempdir().unwrap();
    let mut allowed = HashSet::new();
    allowed.insert("profile_export.jsonl".to_owned());
    let server = ArtifactUploadServer::start(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        root.path().to_path_buf(),
        allowed,
        1,
    )
    .await
    .unwrap();
    let client = test_client(&server, 0);
    let src = root.path().join("payload.bin");
    std::fs::write(&src, b"hello").unwrap();

    let unknown = upload_one(&client, 0, "secret.parquet", &src).await;
    assert!(unknown.is_err(), "unallowed artifact must be rejected");
    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serve_then_download_round_trips_dataset_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("prompts.jsonl");
    let mut file = std::fs::File::create(&src).unwrap();
    for row in 0..2000 {
        writeln!(file, "{{\"text\":\"prompt {row} {}\"}}", "y".repeat(40)).unwrap();
    }
    drop(file);
    let source_bytes = std::fs::read(&src).unwrap();
    assert!(source_bytes.len() > CHUNK_SIZE, "source spans many chunks");

    let mut datasets = HashMap::new();
    datasets.insert(
        "prompts.jsonl".to_owned(),
        aiperf_engine::distributed::artifact_shipping::DatasetSource::Path(src.clone()),
    );
    let server = ArtifactUploadServer::start_with_datasets(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        dir.path().join("controller-temp"),
        HashSet::new(),
        datasets,
        1,
    )
    .await
    .unwrap();
    let client = test_client(&server, 0);

    let dest = dir.path().join("worker-group").join("prompts.jsonl");
    fetch_dataset_to_file(&client, "prompts.jsonl", &dest)
        .await
        .unwrap();
    assert_eq!(
        std::fs::read(&dest).unwrap(),
        source_bytes,
        "downloaded dataset is byte-identical to the source"
    );
    assert!(
        !part_path_for(&dest).exists(),
        "no lingering .part after atomic rename"
    );

    let missing = dir.path().join("worker-group").join("unknown.jsonl");
    assert!(
        fetch_dataset_to_file(&client, "unknown.jsonl", &missing)
            .await
            .is_err(),
        "an unregistered dataset name must be rejected"
    );

    server.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn compiled_dataset_matches_between_original_and_shipped_file() {
    use aiperf_core::rng::RngRoot;
    use aiperf_core::tokenizers::TiktokenTokenizer;
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};

    let dir = tempfile::tempdir().unwrap();
    let src = dir.path().join("prompts.jsonl");
    std::fs::write(
        &src,
        b"{\"text\":\"alpha\",\"output_length\":7}\n\
          {\"text\":\"beta\"}\n\
          {\"session_id\":\"s\",\"text\":\"gamma\"}\n",
    )
    .unwrap();

    let mut datasets = HashMap::new();
    datasets.insert(
        "prompts.jsonl".to_owned(),
        aiperf_engine::distributed::artifact_shipping::DatasetSource::Path(src.clone()),
    );
    let server = ArtifactUploadServer::start_with_datasets(
        ArtifactTlsIdentity::generate().unwrap(),
        "127.0.0.1:0".parse().unwrap(),
        dir.path().join("controller-temp"),
        HashSet::new(),
        datasets,
        1,
    )
    .await
    .unwrap();
    let client = test_client(&server, 0);
    let shipped = dir.path().join("worker-group").join("prompts.jsonl");
    fetch_dataset_to_file(&client, "prompts.jsonl", &shipped)
        .await
        .unwrap();
    server.shutdown().await.unwrap();

    let compile = |path: &Path| {
        let path = path.to_path_buf();
        async move {
            LoaderRegistry::with_core_formats()
                .unwrap()
                .build_dataset(
                    Some("single_turn"),
                    &LoadConfig::new(DatasetSource::Path(path)),
                    &ComposeConfig::new("model", RngRoot::new(Some(4242))),
                    &TiktokenTokenizer::builtin(),
                )
                .await
                .unwrap()
        }
    };
    let original = compile(&src).await;
    let from_shipped = compile(&shipped).await;
    assert_eq!(
        original.conversations(),
        from_shipped.conversations(),
        "recompiling shipped bytes yields the identical conversation list"
    );
}
