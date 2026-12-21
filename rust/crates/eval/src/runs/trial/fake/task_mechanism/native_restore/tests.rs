// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Full container-backed fake under genuine capture/retirement/window succession.

use std::{collections::BTreeMap, rc::Rc, time::Duration};

use crate::execution::{
    Deadline,
    task_runtime::{
        EvalTaskFactory, OpenTaskBudget, PrivateRootArchive, TaskAdmissionRequest, TaskWindowInputs,
    },
};
use crate::model::wire::task::protocol::{
    self as task_protocol, CommandPurpose, InstallRequest, MemberKind, TransferMember,
};
use crate::model::wire::task::runtime::{CommandState, TaskRole, TaskRuntimeError};
use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::clock::SimClock;
use aiperf_workloads::agent::api::environment::{
    EnvLabel, EnvironmentOpenContext, EnvironmentReaper, ResolvedEnvironmentSpec,
};
use sha2::{Digest, Sha256};

use crate::runs::trial::fake::{FakeContainerState, FakeScript};

#[tokio::test(flavor = "current_thread")]
async fn container_backed_restore_uses_original_capture_and_succession_without_reopening_authority()
{
    tokio::task::LocalSet::new()
        .run_until(async {
            let state = FakeContainerState::new(FakeScript::default());
            state
                .lock()
                .store
                .images
                .insert("sha256:native".into(), ("native".into(), BTreeMap::new()));
            let timeline = Rc::new(SimClock::new());
            timeline.advance_to(7_000_000_000);
            let clock: Rc<dyn Clock> = timeline.clone();
            let cleanup = || Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
            let reaper = EnvironmentReaper::new(clock.clone(), 16, 1_000_000_000);
            let factory = EvalTaskFactory::new(state.task_mechanism("native", clock.clone()));
            let label = EnvLabel::new("container-native-carry").unwrap();
            let spec = ResolvedEnvironmentSpec {
                image_platform: None,
                accelerators: Default::default(),
                image: "sha256:native".into(),
                workdir: "/work".into(),
                environment: BTreeMap::new(),
                secret_environment: BTreeMap::new(),
                network_lease: "none".into(),
                user: Some("0".into()),
                cpus: None,
                memory_bytes: None,
                workspace: None,
            };
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec,
                    label: &label,
                    task_id: "native-agent",
                    execution: None,
                    role: TaskRole::Agent,
                })
                .unwrap();
            let mut opened = factory
                .open_task(
                    &prepared,
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    OpenTaskBudget::CurrentV1(cleanup()),
                )
                .await
                .unwrap();
            let source_runtime = opened.task.clone();
            source_runtime.activate_agent(None).unwrap();
            let raw = vec![b'R'; task_protocol::MAX_FRAME_BYTES * 2 + 3];
            let file = TransferMember {
                path: "sessions/history".into(),
                kind: MemberKind::File,
                mode: 0o600,
                length: raw.len() as u64,
                sha256: Sha256::digest(&raw).into(),
            };
            let mut source_root = source_runtime
                .prepare_private_root(
                    InstallRequest {
                        root: "/tmp/source-native".into(),
                        uid: 0,
                        gid: 0,
                        members: vec![file],
                        replace_directories: vec![],
                    },
                    Box::new(std::io::Cursor::new(raw.clone())),
                    &cleanup(),
                )
                .await
                .unwrap();
            state
                .lock()
                .containers
                .get_mut(&source_runtime.identity().resource)
                .unwrap()
                .artifact_links
                .insert(
                    "/tmp/source-native/sessions/link".into(),
                    b"../inert-\xff".to_vec(),
                );
            {
                let mut inner = state.lock();
                let original = inner
                    .containers
                    .get_mut(&source_runtime.identity().resource)
                    .unwrap()
                    .native_metadata
                    .get_mut("/tmp/source-native/sessions/history")
                    .unwrap();
                original.modified_seconds = -9;
                original.modified_nanoseconds = 333;
            }
            let q = source_runtime.quiesce_agent(&cleanup()).await.unwrap();
            let source = source_runtime
                .archive_private_root(&mut source_root, vec!["sessions".into()], &cleanup())
                .await
                .unwrap();
            source.validate_native_data().unwrap();
            assert!(
                source
                    .members
                    .iter()
                    .any(|metadata| metadata.member.kind == MemberKind::Symlink)
            );
            source_runtime
                .retire_private_root(source_root, &cleanup())
                .await
                .unwrap();
            let destination = opened
                .windows
                .advance(q, TaskWindowInputs::default(), &cleanup())
                .await
                .unwrap();
            let allowance =
                ClockDeadline::from_started(clock.clone(), clock.now_ns(), 30_000_000_000);
            let original_start = allowance.started_ns();
            assert_eq!(original_start, 7_000_000_000);
            destination.activate_agent(Some(allowance)).unwrap();
            timeline.advance_to(8_000_000_000);
            let mut destination_root = destination
                .prepare_private_root(
                    InstallRequest {
                        root: "/tmp/destination-native".into(),
                        uid: 0,
                        gid: 0,
                        members: vec![],
                        replace_directories: vec![],
                    },
                    Box::new(tokio::io::empty()),
                    &cleanup(),
                )
                .await
                .unwrap();
            let untrusted = PrivateRootArchive::untrusted_data(
                source.members.clone(),
                source.payload.try_clone().unwrap(),
                source.missing_paths.clone(),
                source.omitted_paths.clone(),
            );
            assert_eq!(
                destination
                    .restore_private_root(&mut destination_root, &untrusted, &cleanup())
                    .await
                    .err(),
                Some(TaskRuntimeError::Admission)
            );
            destination
                .restore_private_root(&mut destination_root, &source, &cleanup())
                .await
                .unwrap();
            assert_eq!(
                destination
                    .restore_private_root(&mut destination_root, &source, &cleanup())
                    .await
                    .err(),
                Some(TaskRuntimeError::Refused)
            );
            assert!(!destination.has_live_command());
            assert_eq!(
                destination.agent_allowance().unwrap().unwrap().started_ns(),
                original_start
            );
            let q = destination.quiesce_agent(&cleanup()).await.unwrap();
            let restored = destination
                .archive_private_root(&mut destination_root, vec!["sessions".into()], &cleanup())
                .await
                .unwrap();
            assert_eq!(restored.members, source.members);
            for (index, metadata) in source.members.iter().enumerate() {
                if metadata.member.kind == MemberKind::Dir {
                    continue;
                }
                let mut original = vec![0; metadata.member.length as usize];
                let mut carried = vec![0; original.len()];
                let mut offset = 0;
                while offset < original.len() {
                    let count = source
                        .read_member_at(index, offset as u64, &mut original[offset..])
                        .unwrap();
                    assert!(count > 0);
                    offset += count;
                }
                let mut offset = 0;
                while offset < carried.len() {
                    let count = restored
                        .read_member_at(index, offset as u64, &mut carried[offset..])
                        .unwrap();
                    assert!(count > 0);
                    offset += count;
                }
                assert_eq!(carried, original);
            }
            destination
                .retire_private_root(destination_root, &cleanup())
                .await
                .unwrap();
            destination
                .validate_quiesced_resources(&q, &cleanup())
                .await
                .unwrap();
            source.validate_native_data().unwrap();
            let log = state.log();
            assert_eq!(
                log.iter()
                    .filter(|entry| entry.starts_with("create:native:"))
                    .count(),
                1
            );
            assert_eq!(
                log.iter()
                    .filter(|entry| entry.as_str() == "private-root-restored:native")
                    .count(),
                1
            );
            assert!(!log.iter().any(
                |entry| entry.starts_with("agent:native") || entry.starts_with("verify:native")
            ));
            let writer = opened
                .windows
                .advance(q, TaskWindowInputs::default(), &cleanup())
                .await
                .unwrap();
            writer.activate_agent(None).unwrap();
            let mut writer_root = writer
                .prepare_private_root(
                    InstallRequest {
                        root: "/tmp/written-native".into(),
                        uid: 0,
                        gid: 0,
                        members: vec![],
                        replace_directories: vec![],
                    },
                    Box::new(tokio::io::empty()),
                    &cleanup(),
                )
                .await
                .unwrap();
            writer
                .restore_private_root(&mut writer_root, &restored, &cleanup())
                .await
                .unwrap();
            let command = writer
                .command(
                    CommandPurpose::Agent,
                    vec![
                        "/bin/sh".into(),
                        "-lc".into(),
                        "write /tmp/written-native/sessions/history updated".into(),
                    ],
                )
                .unwrap();
            let mut session = writer.start(command, &cleanup()).await.unwrap();
            assert!(matches!(
                session
                    .observe(Duration::from_secs(10))
                    .await
                    .unwrap()
                    .state,
                CommandState::Exited { exit_code: 0 }
            ));
            session.settle(Duration::from_secs(10)).await.unwrap();
            let written_q = writer.quiesce_agent(&cleanup()).await.unwrap();
            let written = writer
                .archive_private_root(
                    &mut writer_root,
                    vec!["sessions/history".into()],
                    &cleanup(),
                )
                .await
                .unwrap();
            assert_eq!(written.members.len(), 1);
            assert_eq!(
                written.members[0].member.sha256,
                <[u8; 32]>::from(Sha256::digest(b"updated"))
            );
            let mut changed = [0; 7];
            assert_eq!(written.read_member_at(0, 0, &mut changed).unwrap(), 7);
            assert_eq!(&changed, b"updated");
            {
                let inner = state.lock();
                let container = inner.containers.get(&writer.identity().resource).unwrap();
                assert!(
                    !container
                        .binary_files
                        .contains_key("/tmp/written-native/sessions/history")
                );
                assert_eq!(
                    container
                        .files
                        .get("/tmp/written-native/sessions/history")
                        .map(String::as_str),
                    Some("updated")
                );
            }
            writer
                .install(
                    InstallRequest {
                        root: "/tmp/written-native".into(),
                        uid: 2345,
                        gid: 3456,
                        members: vec![
                            TransferMember {
                                path: "sessions/history".into(),
                                kind: MemberKind::File,
                                mode: 0o644,
                                length: 9,
                                sha256: Sha256::digest(b"installed").into(),
                            },
                            TransferMember {
                                path: "sibling".into(),
                                kind: MemberKind::File,
                                mode: 0o600,
                                length: 4,
                                sha256: Sha256::digest(b"keep").into(),
                            },
                        ],
                        replace_directories: vec![],
                    },
                    Box::new(std::io::Cursor::new(b"installedkeep".to_vec())),
                    &cleanup(),
                )
                .await
                .unwrap();
            let installed = writer
                .archive_private_root(
                    &mut writer_root,
                    vec!["sessions/history".into()],
                    &cleanup(),
                )
                .await
                .unwrap();
            assert_eq!(installed.members.len(), 1);
            let metadata = &installed.members[0];
            assert_eq!(
                (metadata.member.mode, metadata.uid, metadata.gid),
                (0o644, 2345, 3456)
            );
            assert_eq!(
                (metadata.modified_seconds, metadata.modified_nanoseconds),
                (123, 456)
            );
            assert_ne!(
                metadata.modified_seconds,
                written.members[0].modified_seconds
            );
            let mut replacement = [0; 9];
            assert_eq!(installed.read_member_at(0, 0, &mut replacement).unwrap(), 9);
            assert_eq!(&replacement, b"installed");
            writer
                .install(
                    InstallRequest {
                        root: "/tmp/written-native".into(),
                        uid: 3457,
                        gid: 4568,
                        members: vec![TransferMember {
                            path: "sessions".into(),
                            kind: MemberKind::Dir,
                            mode: 0o750,
                            length: 0,
                            sha256: [0; 32],
                        }],
                        replace_directories: vec!["sessions".into()],
                    },
                    Box::new(tokio::io::empty()),
                    &cleanup(),
                )
                .await
                .unwrap();
            let empty = writer
                .archive_private_root(&mut writer_root, vec!["sessions".into()], &cleanup())
                .await
                .unwrap();
            assert_eq!(empty.members.len(), 1);
            assert_eq!(empty.members[0].member.kind, MemberKind::Dir);
            assert_eq!(
                (
                    empty.members[0].member.mode,
                    empty.members[0].uid,
                    empty.members[0].gid
                ),
                (0o750, 3457, 4568)
            );
            assert_eq!(empty.payload.metadata().unwrap().len(), 0);
            assert!(empty.missing_paths.is_empty());
            {
                let inner = state.lock();
                let container = inner.containers.get(&writer.identity().resource).unwrap();
                let prefix = "/tmp/written-native/sessions/";
                assert!(
                    !container
                        .files
                        .keys()
                        .chain(container.binary_files.keys())
                        .chain(container.artifact_links.keys())
                        .chain(container.native_metadata.keys())
                        .any(|path| path.starts_with(prefix))
                );
                assert!(
                    !container
                        .artifact_directories
                        .iter()
                        .any(|path| path.starts_with(prefix))
                );
                assert!(
                    container
                        .artifact_directories
                        .contains("/tmp/written-native/sessions")
                );
                assert_eq!(
                    container
                        .files
                        .get("/tmp/written-native/sibling")
                        .map(String::as_str),
                    Some("keep")
                );
            }
            written.validate_native_data().unwrap();
            installed.validate_native_data().unwrap();
            writer
                .retire_private_root(writer_root, &cleanup())
                .await
                .unwrap();
            writer
                .validate_quiesced_resources(&written_q, &cleanup())
                .await
                .unwrap();
            source.validate_native_data().unwrap();
            restored.validate_native_data().unwrap();
            assert_eq!(
                state
                    .log()
                    .iter()
                    .filter(|entry| entry.as_str() == "agent:native")
                    .count(),
                1
            );
            opened.guard.close().await.unwrap();
            reaper.drain().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}
