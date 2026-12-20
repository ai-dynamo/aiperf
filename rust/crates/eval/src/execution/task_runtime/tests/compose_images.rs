// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original factory/transfer/reaper controls, not Docker load or Fresh admission.

use super::*;
use crate::execution::compose::images::tests::{change_archive, fixture};

#[tokio::test(flavor = "current_thread")]
async fn retained_image_archive_uses_original_factory_reaper_and_framed_install() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let (payloads, expected) = fixture();
            let receipt = opened
                .task
                .install_compose_image_archive(&payloads, 0, "/tmp/image.data", &deadline(&clock))
                .await
                .unwrap();
            assert_eq!(receipt.identity(), &opened.task.identity());
            assert_eq!(receipt.bytes(), expected.len() as u64);
            assert_eq!(receipt.members().len(), 1);
            assert_eq!(receipt.members()[0].mode, 0o600);
            assert_eq!(
                receipt.members()[0].sha256,
                payloads.descriptor().payloads[0].archive.sha256
            );
            let installs = fake.installs();
            assert_eq!(installs.len(), 1);
            assert_eq!(installs[0].0.root, "/tmp");
            assert_eq!(installs[0].0.members[0].path, "image.data");
            assert_eq!(installs[0].1, expected);
            assert!(fake.commands().is_empty());
            assert!(!opened.task.has_live_command());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn invalid_image_index_has_no_install_and_changed_bytes_keep_transfer_fenced() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let (opened, reaper, clock) = open(&fake).await;
            let (payloads, _) = fixture();
            let invalid = opened
                .task
                .install_compose_image_archive(
                    &payloads,
                    usize::MAX,
                    "/tmp/image.data",
                    &deadline(&clock),
                )
                .await;
            assert_eq!(invalid.err(), Some(TaskRuntimeError::Admission));
            assert!(fake.installs().is_empty());
            assert!(!opened.task.has_live_command());
            // Change the actual retained file without changing its description.
            // This is a DATA-integrity negative, not an original-source-join proof.
            change_archive(&payloads);
            let changed = opened
                .task
                .install_compose_image_archive(&payloads, 0, "/tmp/image.data", &deadline(&clock))
                .await;
            assert!(changed.is_err());
            assert!(opened.task.has_live_command());
            assert!(fake.installs().is_empty());
            assert!(fake.commands().is_empty());
            opened.guard.close().await.unwrap();
            reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn abandoned_install_observer_keeps_reaper_pending_until_terminal_frame() {
    fn poll_once<F: std::future::Future>(
        future: &mut std::pin::Pin<Box<F>>,
    ) -> std::task::Poll<F::Output> {
        future
            .as_mut()
            .poll(&mut std::task::Context::from_waker(std::task::Waker::noop()))
    }
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            fake.hold_install(true);
            let (opened, reaper, clock) = open(&fake).await;
            let (payloads, expected) = fixture();
            let dl = deadline(&clock);
            let mut observer = Box::pin(opened.task.install_compose_image_archive(
                &payloads,
                0,
                "/tmp/image.data",
                &dl,
            ));
            // Drive the spawned framed operation until the helper consumed the
            // complete DATA stream (source EOF) while withholding its terminal
            // frame.
            loop {
                assert!(poll_once(&mut observer).is_pending());
                if !fake.installs().is_empty() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            // Abandoning the observer must not release the framed operation's
            // custody: the reaper registration outlives the caller future.
            drop(observer);
            let drain = tokio::task::spawn_local({
                let reaper = reaper.clone();
                async move { reaper.drain().await }
            });
            tokio::task::yield_now().await;
            tokio::task::yield_now().await;
            assert!(!drain.is_finished());
            fake.hold_install(false);
            drain.await.unwrap();
            let installs = fake.installs();
            assert_eq!(installs.len(), 1);
            assert_eq!(installs[0].1, expected);
            opened.guard.close().await.unwrap();
        })
        .await;
}
