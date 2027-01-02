// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual process, socket and lifecycle integration proof.

use aiperf_engine::distributed::worker_group::WorkerGroupOtelDrainRelease;
use aiperf_engine::distributed::worker_group::probe::terminal_otel_drain_authorized;
use anyhow::Result;
use std::time::Duration;

#[tokio::test]
async fn report_commit_timeout_retires_terminal_thread_without_acknowledging() {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let (complete, complete_receiver) = tokio::sync::oneshot::channel();
    let thread = std::thread::spawn(move || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?
            .block_on(async move {
                assert!(
                    !terminal_otel_drain_authorized(
                        0,
                        std::future::pending(),
                        sender,
                        complete_receiver,
                    )
                    .await?,
                    "no false drain acknowledgement"
                );
                Ok(())
            })
    });
    let mut release =
        WorkerGroupOtelDrainRelease::from_parts_for_probe(0, receiver, complete, thread);
    assert!(
        !tokio::time::timeout(
            std::time::Duration::from_secs(2),
            release.await_report_commit(std::time::Duration::from_millis(1), false),
        )
        .await
        .expect("terminal cleanup deadline")
        .unwrap()
    );
    assert!(
        !release.has_thread_for_probe(),
        "terminal thread must be joined"
    );
}

#[tokio::test]
async fn artifact_upload_error_retires_otel_terminal_thread_without_acknowledging() {
    for is_released in [false, true] {
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let (complete, complete_receiver) = tokio::sync::oneshot::channel();
        let (finished, exited) = tokio::sync::oneshot::channel();
        let thread = std::thread::spawn(move || {
            let outcome = (|| -> Result<bool> {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()?;
                runtime.block_on(terminal_otel_drain_authorized(
                    0,
                    async move {
                        if !is_released {
                            std::future::pending::<()>().await;
                        }
                        Ok(())
                    },
                    sender,
                    complete_receiver,
                ))
            })();
            // The runtime has retired before the observer sees this signal.
            let _ = finished.send(outcome);
            Ok(())
        });
        let mut release =
            WorkerGroupOtelDrainRelease::from_parts_for_probe(0, receiver, complete, thread);
        if is_released {
            assert!(
                release
                    .await_report_commit(std::time::Duration::from_secs(2), false)
                    .await
                    .unwrap()
            );
        }
        let upload_result: Result<()> = Err(anyhow::anyhow!("artifact upload failed"));
        let result = (|| -> Result<()> {
            let _release = release;
            upload_result?;
            Ok(())
        })();
        assert!(result.is_err());
        assert!(
            !tokio::time::timeout(std::time::Duration::from_secs(2), exited)
                .await
                .expect("dropped upload-error guard must retire its terminal runtime")
                .unwrap()
                .unwrap(),
            "upload-error cleanup must not authorize a drain acknowledgement"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_group_finalization_deadline_includes_controller_connect() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("unresponsive controller");
    let coordinate = format!(
        "tcp://{}",
        listener.local_addr().expect("controller address")
    );
    let bootstrap = std::sync::Arc::new(
        aiperf_core::protocol::controller::PrivateBootstrapMaterial::generate(
            aiperf_core::protocol::controller::join::TrustMode::Token,
            aiperf_core::protocol::controller::join::projection::LocalSecretSlots::default(),
        )
        .unwrap(),
    );
    // A live TCP socket that never speaks Velo forces connection itself to
    // remain pending; the outer bound catches accidental 60-second retries.
    let host = aiperf_engine::distributed::worker_group::probe::FinalizerHost::start(
        coordinate, 0, bootstrap,
    )
    .expect("isolated finalizer host");
    let error = tokio::time::timeout(
        Duration::from_secs(2),
        host.send_finalized(0, Duration::from_millis(100)),
    )
    .await
    .expect("overall finalizer deadline covers connection")
    .expect_err("unresponsive controller must exceed the finalizer deadline");
    assert!(
        error.to_string().contains("finalize signal exceeded"),
        "{error:#}"
    );
}
