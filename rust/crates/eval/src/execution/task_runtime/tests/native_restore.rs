// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual capture, retirement and window advancement before native restoration.

use super::*;
use crate::execution::task_runtime::{
    PreparedPrivateRoot, PrivateRootArchive, TaskRuntime, TaskWindowInputs,
};
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::exchange::redact::PersistenceSecrets;
use aiperf_core::model::exchange::redact::SecretValues;

const RAW: &[u8] = b"{\"native\":\"original history\",\"version\":1}\n";

struct Fixture {
    opened: OpenedTask,
    reaper: Rc<EnvironmentReaper>,
    clock: Rc<dyn Clock>,
    actor: Rc<TaskRuntime>,
    root: PreparedPrivateRoot,
    source: PrivateRootArchive,
    scope: PersistenceSecrets,
}

async fn fixture(
    fake: &FakeMechanism,
    clock: Rc<dyn Clock>,
    allowance: Option<ClockDeadline>,
) -> Fixture {
    fixture_with_raw(fake, clock, allowance, RAW).await
}

async fn fixture_with_raw(
    fake: &FakeMechanism,
    clock: Rc<dyn Clock>,
    allowance: Option<ClockDeadline>,
    raw: &[u8],
) -> Fixture {
    let (mut opened, reaper, clock) = open_spec_clock(fake, &spec(), clock).await;
    let first = opened.task.clone();
    let scope = PersistenceSecrets::new(SecretValues::new(["original-private-mcp".into()]));
    first.bind_persistence_secrets(scope.clone()).unwrap();
    first.activate_agent(None).unwrap();
    let mut source_root = first
        .prepare_private_root(
            InstallRequest {
                root: "/tmp/native-source".into(),
                uid: 0,
                gid: 0,
                members: vec![],
                replace_directories: vec![],
            },
            Box::new(tokio::io::empty()),
            &deadline(&clock),
        )
        .await
        .unwrap();
    fake.set_export_file("/tmp/native-source/history.jsonl".into(), raw.to_vec());
    scope
        .extend(&SecretValues::new(["original-private-gateway".into()]))
        .unwrap();
    let q = first.quiesce_agent(&deadline(&clock)).await.unwrap();
    let source = first
        .archive_private_root(
            &mut source_root,
            vec!["history.jsonl".into()],
            &deadline(&clock),
        )
        .await
        .unwrap();
    first
        .retire_private_root(source_root, &deadline(&clock))
        .await
        .unwrap();
    let actor = opened
        .windows
        .advance(q, TaskWindowInputs::default(), &deadline(&clock))
        .await
        .unwrap();
    let scope = PersistenceSecrets::new(SecretValues::new(["current-private-value".into()]));
    actor.bind_persistence_secrets(scope.clone()).unwrap();
    actor.activate_agent(allowance).unwrap();
    let root = actor
        .prepare_private_root(
            InstallRequest {
                root: "/tmp/native-destination".into(),
                uid: 0,
                gid: 0,
                members: vec![],
                replace_directories: vec![],
            },
            Box::new(tokio::io::empty()),
            &deadline(&clock),
        )
        .await
        .unwrap();
    Fixture {
        opened,
        reaper,
        clock,
        actor,
        root,
        source,
        scope,
    }
}

impl Fixture {
    async fn close(self) {
        let q = self
            .actor
            .quiesce_agent(&deadline(&self.clock))
            .await
            .unwrap();
        self.actor
            .retire_private_root(self.root, &deadline(&self.clock))
            .await
            .unwrap();
        self.actor
            .validate_quiesced_resources(&q, &deadline(&self.clock))
            .await
            .unwrap();
        self.opened.guard.close().await.unwrap();
        self.reaper.drain().await;
    }
}

#[tokio::test(flavor = "current_thread")]
async fn original_capture_restores_distinct_later_root_without_new_command_or_privacy_delivery() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let original = f.source.members.clone();
            let receipt = f
                .actor
                .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                .await
                .unwrap();
            assert_eq!(receipt.identity(), &f.actor.identity());
            assert_eq!(receipt.bytes(), RAW.len() as u64);
            assert_eq!(fake.native_restore_requests(), 1);
            assert_eq!(fake.native_restored_members(), vec![original]);
            assert!(fake.commands().is_empty());
            assert_eq!(fake.creates(), 1);
            assert!(f.actor.agent_allowance().unwrap().is_none());
            let redactions = f.actor.capture_redactions().unwrap();
            assert!(redactions.contains_text("original-private-mcp"));
            assert!(redactions.contains_text("original-private-gateway"));
            assert!(
                f.scope
                    .snapshot()
                    .unwrap()
                    .contains_text("original-private-mcp")
            );
            let command = f
                .actor
                .command(CommandPurpose::Agent, vec!["actual-cli".into()])
                .unwrap();
            assert!(
                !command
                    .environment
                    .values()
                    .any(|value| value.contains("original-private-"))
            );
            let mut bytes = vec![0; RAW.len()];
            assert_eq!(
                f.source.read_member_at(0, 0, &mut bytes).unwrap(),
                RAW.len()
            );
            assert_eq!(bytes, RAW);
            f.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn same_shape_import_and_changed_native_fields_never_grant_restore_authority() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let imported = PrivateRootArchive::untrusted_data(
                f.source.members.clone(),
                f.source.payload.try_clone().unwrap(),
                vec![],
                vec![],
            );
            imported.validate_native_data().unwrap();
            assert_eq!(
                f.actor
                    .restore_private_root(&mut f.root, &imported, &deadline(&f.clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Admission)
            );
            let original = f.source.members.clone();
            for field in 0..11 {
                match field {
                    0 => f.source.members[0].uid ^= 1,
                    1 => f.source.members[0].gid ^= 1,
                    2 => f.source.members[0].member.mode ^= 0o111,
                    3 => f.source.members[0].modified_seconds += 1,
                    4 => f.source.members[0].modified_nanoseconds += 1,
                    5 => f.source.members[0].member.path.push_str("-changed"),
                    6 => f.source.members[0].member.length += 1,
                    7 => f.source.members[0].member.sha256[0] ^= 1,
                    8 => f.source.members[0].member.kind = MemberKind::Symlink,
                    9 => f.source.missing_paths.push("different-missing".into()),
                    _ => f.source.omitted_paths.push("different-special".into()),
                }
                assert_eq!(
                    f.actor
                        .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                        .await
                        .err(),
                    Some(TaskRuntimeError::Protocol),
                    "field {field}"
                );
                assert_eq!(fake.native_restore_requests(), 0);
                f.source.members = original.clone();
                f.source.missing_paths.clear();
                f.source.omitted_paths.clear();
            }
            f.actor
                .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                .await
                .unwrap();
            assert_eq!(fake.native_restore_requests(), 1);
            f.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn mutated_raw_bytes_and_same_bytes_reconstructed_file_are_refused_before_privileged_frames()
{
    use std::{io::Write, os::unix::fs::FileExt};
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            f.source.payload.write_at(b"X", 0).unwrap();
            assert_eq!(
                f.actor
                    .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Protocol)
            );
            assert_eq!(fake.native_restore_requests(), 0);
            f.source.payload.write_at(&RAW[..1], 0).unwrap();
            let mut replacement = tempfile::tempfile().unwrap();
            replacement.write_all(RAW).unwrap();
            let original =
                std::mem::replace(&mut f.source.payload, std::sync::Arc::new(replacement));
            assert_eq!(
                f.actor
                    .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Protocol)
            );
            assert_eq!(fake.native_restore_requests(), 0);
            f.source.payload = original;
            f.actor
                .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                .await
                .unwrap();
            f.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn unrelated_actual_resource_cannot_borrow_original_native_lineage() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let foreign = FakeMechanism::new();
            let (other, reaper, clock) = open(&foreign).await;
            other.task.activate_agent(None).unwrap();
            let mut root = other
                .task
                .prepare_private_root(
                    InstallRequest {
                        root: "/tmp/other".into(),
                        uid: 0,
                        gid: 0,
                        members: vec![],
                        replace_directories: vec![],
                    },
                    Box::new(tokio::io::empty()),
                    &deadline(&clock),
                )
                .await
                .unwrap();
            assert_eq!(
                other
                    .task
                    .restore_private_root(&mut root, &f.source, &deadline(&clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Identity)
            );
            assert_eq!(foreign.native_restore_requests(), 0);
            other.task.quiesce_agent(&deadline(&clock)).await.unwrap();
            other
                .task
                .retire_private_root(root, &deadline(&clock))
                .await
                .unwrap();
            other.guard.close().await.unwrap();
            reaper.drain().await;
            f.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn expired_original_allowance_starts_no_restore_and_keeps_original_cleanup_available() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let allowance = ClockDeadline::from_started(clock.clone(), 0, 100);
            let mut f = fixture(&fake, clock, Some(allowance)).await;
            sim.advance_to(100);
            assert_eq!(
                f.actor
                    .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Deadline)
            );
            assert_eq!(fake.native_restore_requests(), 0);
            let original = f.actor.agent_allowance().unwrap().unwrap();
            assert_eq!((original.started_ns(), original.timeout_ns()), (0, 100));
            assert!(original.remaining_ns().is_none());
            assert!(fake.commands().is_empty());
            f.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn abandoned_restore_observer_keeps_original_transport_for_late_settlement_and_retirement() {
    use crate::execution::task_runtime::test_support::NativeRestoreBoundary;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let (reached, release) = fake.pause_native_restore(NativeRestoreBoundary::Completion);
            let cleanup = deadline(&f.clock);
            let mut restore = f
                .actor
                .restore_private_root(&mut f.root, &f.source, &cleanup);
            tokio::select! {
                _ = &mut restore => panic!("restore completed before protected response"),
                result = reached => result.unwrap(),
            }
            drop(restore);
            assert!(f.actor.has_live_command());
            release.send(()).unwrap();
            // Original quiescence drains this retained private operation under
            // the injected cleanup deadline, not a guessed scheduler yield count.
            f.actor.quiesce_agent(&cleanup).await.unwrap();
            assert!(!f.actor.has_live_command());
            assert_eq!(fake.native_restore_requests(), 1);
            assert_eq!(
                fake.native_restored_members(),
                vec![f.source.members.clone()]
            );
            assert!(fake.commands().is_empty());
            f.source.validate_native_data().unwrap();
            f.close().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn restore_acknowledgment_without_original_identity_keeps_error_but_allows_original_cleanup()
{
    use crate::execution::task_runtime::test_support::NativeRestoreBoundary;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let (reached, release) = fake.pause_native_restore(NativeRestoreBoundary::Completion);
            let cleanup = deadline(&f.clock);
            let mut restore = f
                .actor
                .restore_private_root(&mut f.root, &f.source, &cleanup);
            tokio::select! {
                _ = &mut restore => panic!("restore completed before protected response"),
                result = reached => result.unwrap(),
            }
            fake.replace_generation();
            release.send(()).unwrap();
            assert_eq!(restore.await.err(), Some(TaskRuntimeError::Identity));
            assert!(!f.actor.has_live_command());
            assert_eq!(fake.native_restore_requests(), 1);
            assert!(fake.commands().is_empty());
            assert_eq!(
                f.actor.quiesce_agent(&cleanup).await.err(),
                Some(TaskRuntimeError::Identity)
            );
            f.source.validate_native_data().unwrap();
            // The complete original frame does not validate the moved identity,
            // but its same held control can independently retire the old root.
            f.opened.guard.close().await.unwrap();
            assert_eq!(fake.private_root_retirements(), 2);
            assert_eq!(fake.deletes(), 1);
            f.reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn recreate_first_observed_inside_restore_refuses_old_root_effects_and_new_receipt() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let original = f.root.identity().clone();
            let attached = fake.attachments();
            assert_eq!(f.actor.identity(), original);
            fake.recreate_unretired();
            // The runtime has not inspected/adopted the new generation yet.
            assert_eq!(f.actor.identity(), original);
            assert_eq!(
                f.actor
                    .restore_private_root(&mut f.root, &f.source, &deadline(&f.clock))
                    .await
                    .err(),
                Some(TaskRuntimeError::Identity)
            );
            assert_ne!(f.actor.identity(), original);
            assert_eq!(f.root.identity(), &original);
            assert_eq!(fake.native_restore_requests(), 0);
            assert!(fake.native_restored_members().is_empty());
            assert!(!f.actor.has_live_command());
            assert_eq!(fake.attachments(), attached);
            assert!(fake.commands().is_empty());
            f.source.validate_native_data().unwrap();
            let q = f.actor.quiesce_agent(&deadline(&f.clock)).await.unwrap();
            f.actor
                .retire_private_resources(&q, &deadline(&f.clock))
                .await
                .unwrap();
            assert_eq!(fake.private_root_retirements(), 2);
            assert_eq!(fake.attachments(), attached);
            f.opened.guard.close().await.unwrap();
            // This fixture has no resource-custody recorder: only current backend
            // deletion is observed, independently of both original root retirements.
            assert_eq!(fake.deletes(), 1);
            f.reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn close_during_restore_keeps_complete_frame_for_original_root_retirement() {
    use crate::execution::task_runtime::test_support::NativeRestoreBoundary;
    use std::future::Future;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let mut f = fixture(&fake, Rc::new(SimClock::new()), None).await;
            let (reached, release) = fake.pause_native_restore(NativeRestoreBoundary::Completion);
            let cleanup = deadline(&f.clock);
            let mut restore = f
                .actor
                .restore_private_root(&mut f.root, &f.source, &cleanup);
            tokio::select! {
                _ = &mut restore => panic!("restore completed before protected response"),
                result = reached => result.unwrap(),
            }
            let attached = fake.attachments();
            let mut closing = Box::pin(f.opened.guard.close());
            std::future::poll_fn(|cx| {
                assert!(closing.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            f.actor.wait_lifecycle_close_for_test().await;
            assert!(matches!(
                f.actor.command_context(),
                Err(TaskRuntimeError::Closed)
            ));
            release.send(()).unwrap();
            let (restored, closed) = tokio::join!(restore, closing);
            assert_eq!(restored.err(), Some(TaskRuntimeError::Closed));
            closed.unwrap();
            assert_eq!(fake.private_root_retirements(), 2);
            assert_eq!(fake.native_restore_requests(), 1);
            assert_eq!(fake.attachments(), attached);
            assert_eq!(fake.deletes(), 1);
            assert!(fake.commands().is_empty());
            f.reaper.drain().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn original_expiry_completes_inflight_frame_then_aborts_same_stream_before_publication() {
    use crate::execution::task_runtime::test_support::NativeRestoreBoundary;
    tokio::task::LocalSet::new()
        .run_until(async {
            let fake = FakeMechanism::new();
            let sim = Rc::new(SimClock::new());
            let clock: Rc<dyn Clock> = sim.clone();
            let allowance = ClockDeadline::from_started(clock.clone(), 0, 100);
            // Larger than the fake transport: the first frame is genuinely in flight
            // when the helper pauses after metadata, not an invented terminal state.
            let raw = vec![b'R'; crate::model::wire::task::protocol::MAX_FRAME_BYTES * 2];
            let mut f = fixture_with_raw(&fake, clock, Some(allowance), &raw).await;
            let (reached, release) = fake.pause_native_restore(NativeRestoreBoundary::Payload);
            let cleanup = deadline(&f.clock);
            let mut restore = f
                .actor
                .restore_private_root(&mut f.root, &f.source, &cleanup);
            tokio::select! {
                _ = &mut restore => panic!("restore completed before payload"),
                result = reached => result.unwrap(),
            }
            sim.advance_to(100);
            release.send(()).unwrap();
            assert_eq!(restore.await.err(), Some(TaskRuntimeError::Deadline));
            assert!(!f.actor.has_live_command());
            assert_eq!(fake.native_restore_requests(), 1);
            assert!(fake.native_restored_members().is_empty());
            assert!(fake.commands().is_empty());
            let original = f.actor.agent_allowance().unwrap().unwrap();
            assert_eq!((original.started_ns(), original.timeout_ns()), (0, 100));
            f.source.validate_native_data().unwrap();
            f.close().await;
        })
        .await;
}
