// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real Git controls for the private baseline kernel; not full program acceptance.

use super::*;
use std::{
    io::Write,
    path::Path,
    process::{Command, Output, Stdio},
};

#[tokio::test(flavor = "current_thread")]
async fn framed_baseline_pack_install_retains_actual_binary_bytes_on_its_resource() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::model::wire::task::runtime::TaskRole;
            use crate::runs::trial::{
                HarborWorker, LocalProvider,
                fake::{FakeContainerState, FakeScript},
            };
            use aiperf_core::clock::Clock;
            use aiperf_core::clock::SimClock;
            let source = repository("sha1");
            std::fs::write(source.path().join("binary"), [0, 255, 0, 128]).unwrap();
            let snapshot = capture_native(source.path());
            let task = crate::runs::trial::shared_tests::task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let image = crate::runs::trial::provision_task_image(&task, &svc)
                .await
                .unwrap();
            let spec = crate::runs::trial::environment_spec(&task, &image.image_id, "none");
            let opened = crate::runs::trial::open_task(&svc, &spec, TaskRole::Verifier, None, None)
                .await
                .unwrap();
            let context = opened.task.command_context().unwrap();
            let request = InstallRequest {
                root: INSTALL_ROOT.into(),
                uid: context.uid,
                gid: context.gid,
                replace_directories: Vec::new(),
                members: vec![TransferMember {
                    path: PACK_LEAF.into(),
                    kind: MemberKind::File,
                    mode: 0o600,
                    length: snapshot.pack.length,
                    sha256: snapshot.pack.sha256,
                }],
            };
            assert!(
                state
                    .fresh_baseline_pack(&opened.task.identity().resource)
                    .is_none()
            );
            let receipt = opened
                .task
                .install(
                    request,
                    Box::new(snapshot.pack_reader().unwrap()),
                    &Deadline::from_timeout(clock.clone(), std::time::Duration::from_secs(60)),
                )
                .await
                .unwrap();
            assert_eq!(receipt.identity(), &opened.task.identity());
            let installed = state
                .fresh_baseline_pack(&opened.task.identity().resource)
                .unwrap();
            assert_eq!(
                identify(ArtifactReader::from_held(&installed, snapshot.pack.length).unwrap())
                    .unwrap(),
                snapshot.pack
            );
            assert!(!opened.task.has_live_command());
            drop(opened.windows);
            opened.guard.close().await.unwrap();
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
            assert_eq!(
                identify(ArtifactReader::from_held(&installed, snapshot.pack.length).unwrap())
                    .unwrap(),
                snapshot.pack
            );
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_during_framed_install_or_pending_index_pack_keeps_real_cleanup_custody() {
    tokio::task::LocalSet::new().run_until(async {
        use crate::runs::trial::{HarborWorker, LocalProvider, fake::{FakeContainerState, FakeScript}};
        use aiperf_core::clock::Clock;
        use aiperf_core::clock::SimClock;
        use crate::model::wire::task::runtime::TaskRole;
        use std::future::Future;
        for hold_install in [true, false] {
            let source = repository("sha1");
            std::fs::write(source.path().join("inherited"), b"42").unwrap();
            let snapshot = capture_native(source.path());
            let task = crate::runs::trial::shared_tests::task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker = HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let image = crate::runs::trial::provision_task_image(&task, &svc).await.unwrap();
            let spec = crate::runs::trial::environment_spec(&task, &image.image_id, "none");
            let opened = crate::runs::trial::open_task(&svc, &spec, TaskRole::Verifier, None, None).await.unwrap();
            let identity = opened.task.identity();
            let context = opened.task.command_context().unwrap().clone();
            let (ready, mut release) = if hold_install {
                state.pause_next_fresh_pack(&task.manifest.name)
            } else {
                state.pause_next_harness_result(&task.manifest.name, vec![
                    "/bin/sh".into(), "-c".into(),
                    BaselineSnapshot::restore_script(&snapshot.tree, snapshot.object_format),
                    "aiperf-fresh-baseline".into(), format!("{INSTALL_ROOT}/{PACK_LEAF}"),
                ])
            };
            let cancellation = CancelLatch::new();
            let mut restoration = Box::pin(snapshot.restore(&opened.task, &context, &svc, Some(&cancellation)));
            tokio::select! {
                result = &mut restoration => panic!("restoration ended before actual hold: {result:?}"),
                ready = ready => ready.unwrap(),
            }
            assert!(opened.task.has_live_command());
            assert_eq!(state.live_containers(), 1);
            cancellation.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
            if hold_install {
                assert!(restoration.await.is_err());
                assert!(opened.task.has_live_command(), "dropping install observer must not clear actual transfer custody");
                assert!(state.fresh_baseline_pack(&identity.resource).is_none(), "partial bytes must not promote to accepted pack");
                drop(opened.windows);
                opened.guard.close().await.unwrap();
                // Original transport custody aborts the held real helper; its
                // receiver dropping proves the incomplete file owner was released.
                release.closed().await;
            } else {
                // Native index-pack/materialization effects have really completed,
                // but their actual terminal is still held. This is a pending
                // settlement control, not proof of killing native Git mid-read.
                let mut poll_context = std::task::Context::from_waker(std::task::Waker::noop());
                assert!(restoration.as_mut().poll(&mut poll_context).is_pending(), "original session settlement cannot be skipped on cancellation");
                assert!(opened.task.has_live_command());
                assert!(state.log().iter().any(|entry| entry == &format!("fresh-baseline-restored:{}:{}", task.manifest.name, identity.resource)));
                release.send(()).unwrap();
                assert!(restoration.await.is_err());
                assert!(!opened.task.has_live_command(), "actual terminal must settle before return");
                drop(opened.windows);
                opened.guard.close().await.unwrap();
            }
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
            assert!(state.log().iter().all(|entry| !entry.starts_with("verify:")));
        }
    }).await;
}

pub(super) struct ValidationGate {
    reached: std::sync::Mutex<Option<tokio::sync::oneshot::Sender<()>>>,
    released: std::sync::Mutex<bool>,
    release: std::sync::Condvar,
}

impl ValidationGate {
    pub(super) fn pause(&self) {
        if let Some(reached) = self.reached.lock().unwrap().take() {
            let _ = reached.send(());
        }
        let mut released = self.released.lock().unwrap();
        while !*released {
            released = self.release.wait(released).unwrap();
        }
    }
}

struct ReleaseValidation(Arc<ValidationGate>);
impl Drop for ReleaseValidation {
    fn drop(&mut self) {
        *self.0.released.lock().unwrap() = true;
        self.0.release.notify_all();
    }
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_held_validation_registers_no_install_and_awaits_actual_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::model::wire::task::runtime::TaskRole;
            use crate::runs::trial::{
                HarborWorker, LocalProvider,
                fake::{FakeContainerState, FakeScript},
            };
            use aiperf_core::clock::Clock;
            use aiperf_core::clock::SimClock;
            let source = repository("sha1");
            let mut snapshot = capture_native(source.path());
            let (reached, observed) = tokio::sync::oneshot::channel();
            let gate = Arc::new(ValidationGate {
                reached: std::sync::Mutex::new(Some(reached)),
                released: std::sync::Mutex::new(false),
                release: std::sync::Condvar::new(),
            });
            snapshot.validation_gate = Some(gate.clone());
            // Panic also releases the actual blocking worker, preventing a stuck drain.
            let release = ReleaseValidation(gate.clone());
            let task = crate::runs::trial::shared_tests::task(false);
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            let image = crate::runs::trial::provision_task_image(&task, &svc)
                .await
                .unwrap();
            let spec = crate::runs::trial::environment_spec(&task, &image.image_id, "none");
            let opened = crate::runs::trial::open_task(&svc, &spec, TaskRole::Verifier, None, None)
                .await
                .unwrap();
            let context = opened.task.command_context().unwrap().clone();
            assert!(!opened.task.has_live_command());
            let cancellation = CancelLatch::new();
            let restoration = snapshot.restore(&opened.task, &context, &svc, Some(&cancellation));
            let cancel = async {
                observed.await.unwrap();
                cancellation.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
            };
            let (result, ()) = tokio::join!(restoration, cancel);
            assert!(result.is_err());
            // No yield: install sets the real transfer flag synchronously at CALL.
            // The held validation worker has not been released yet.
            assert!(
                !opened.task.has_live_command(),
                "cancelled validation registered an install"
            );
            assert_eq!(
                state.live_containers(),
                1,
                "cancellation is not physical release"
            );
            assert!(
                state
                    .log()
                    .iter()
                    .all(|entry| !entry.starts_with("verify:"))
            );
            drop(release);
            drop(opened.windows);
            opened.guard.close().await.unwrap();
            worker.close().await;
            assert_eq!(
                Arc::strong_count(&gate),
                2,
                "actual validation worker must be joined"
            );
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

fn shell(directory: &Path) -> Command {
    let mut command = Command::new("/bin/sh");
    command
        .current_dir(directory)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap())
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env("GIT_CONFIG_GLOBAL", "/dev/null")
        .env("LC_ALL", "C");
    command
}

fn run(directory: &Path, script: &str) -> Output {
    let output = shell(directory).arg("-c").arg(script).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    output
}

fn repository(format: &str) -> tempfile::TempDir {
    let directory = tempfile::tempdir().unwrap();
    run(
        directory.path(),
        &format!("git init -q --object-format={format}"),
    );
    std::fs::write(directory.path().join("original"), b"original\n").unwrap();
    run(
        directory.path(),
        "git add -A && git -c user.name=Fixture -c user.email=fixture@example.invalid commit -qm original",
    );
    directory
}

fn capture_native(directory: &Path) -> BaselineSnapshot {
    let file = tempfile::tempfile().unwrap();
    let output = shell(directory)
        .arg("-c")
        .arg(capture_script())
        .stdout(Stdio::from(file.try_clone().unwrap()))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let length = file.metadata().unwrap().len();
    let identity = identify(ArtifactReader::from_held(&file, length).unwrap()).unwrap();
    BaselineSnapshot::from_held(Arc::new(file), identity).unwrap()
}

fn restore_native(snapshot: &BaselineSnapshot, directory: &Path) {
    let mut pack = tempfile::NamedTempFile::new().unwrap();
    io::copy(&mut snapshot.pack_reader().unwrap(), &mut pack).unwrap();
    pack.as_file().sync_all().unwrap();
    let output = shell(directory)
        .arg("-c")
        .arg(BaselineSnapshot::restore_script(
            &snapshot.tree,
            snapshot.object_format,
        ))
        .arg("aiperf-fresh-baseline")
        .arg(pack.path())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn empty_second_delta_restores_inherited_state_without_rerunning_setup() {
    let source = repository("sha1");
    let first = capture_native(source.path());
    std::fs::write(source.path().join("x"), b"42").unwrap();
    std::fs::write(source.path().join("setup-count"), b"1").unwrap();
    let second = capture_native(source.path());
    assert_ne!(first.tree, second.tree);
    let freeze = tempfile::tempdir().unwrap();
    run(
        source.path(),
        &crate::runs::trial::freeze_script(&second.tree, freeze.path().to_str().unwrap()),
    );
    assert!(
        std::fs::read(freeze.path().join("patch.diff"))
            .unwrap()
            .is_empty()
    );
    // A later capture replaced the original backing directory, but both original
    // private spools remain complete. No source object path is used for restore.
    std::fs::remove_dir_all(source.path().join(".git/aiperf-baseline")).unwrap();
    let first_grader = repository("sha1");
    let second_grader = repository("sha1");
    restore_native(&first, first_grader.path());
    assert!(!first_grader.path().join("x").exists());
    restore_native(&second, second_grader.path());
    let applied = run(
        second_grader.path(),
        &crate::runs::trial::apply_script(&second.tree, None),
    );
    assert_eq!(applied.stdout, b"aiperf-apply:empty\n");
    assert_eq!(
        std::fs::read(second_grader.path().join("x")).unwrap(),
        b"42"
    );
    assert_eq!(
        std::fs::read(second_grader.path().join("setup-count")).unwrap(),
        b"1"
    );
    std::fs::write(second_grader.path().join("x"), b"verifier-only").unwrap();
    assert_eq!(std::fs::read(source.path().join("x")).unwrap(), b"42");
    assert_eq!(
        std::fs::read(source.path().join("setup-count")).unwrap(),
        b"1"
    );
}

#[cfg(unix)]
#[test]
fn complete_tree_closure_preserves_git_files_and_deletes_fresh_extras() {
    use std::os::unix::fs::{PermissionsExt, symlink};
    for format in ["sha1", "sha256"] {
        let source = repository(format);
        std::fs::remove_file(source.path().join("original")).unwrap();
        std::fs::write(source.path().join("binary"), [0, 255, 0, 1]).unwrap();
        std::fs::write(source.path().join("non-ASCII-é"), b"source").unwrap();
        std::fs::write(source.path().join("executable"), b"#!/bin/sh\nexit 0\n").unwrap();
        std::fs::set_permissions(
            source.path().join("executable"),
            std::fs::Permissions::from_mode(0o755),
        )
        .unwrap();
        symlink("binary", source.path().join("link")).unwrap();
        std::fs::write(source.path().join(".gitignore"), b"ignored-private\n").unwrap();
        std::fs::write(source.path().join("ignored-private"), b"private-not-in-Git").unwrap();
        std::fs::write(
            source.path().join(".git/private-config-sentinel"),
            b"private-not-in-Git",
        )
        .unwrap();
        let snapshot = capture_native(source.path());
        let original_commit = snapshot.commit.clone();
        // Drop ALL original source/object backing before a genuinely independent
        // repository imports the exact held pack, not an alternate or thin pack.
        drop(source);
        let grader = repository(format);
        std::fs::write(grader.path().join("fresh-extra"), b"must be deleted").unwrap();
        std::fs::write(grader.path().join(".gitignore"), b"ignored-private\n").unwrap();
        std::fs::write(
            grader.path().join("ignored-private"),
            b"ignored image state",
        )
        .unwrap();
        restore_native(&snapshot, grader.path());
        assert!(!grader.path().join("original").exists());
        assert!(!grader.path().join("fresh-extra").exists());
        assert_eq!(
            std::fs::read(grader.path().join("binary")).unwrap(),
            [0, 255, 0, 1]
        );
        assert_eq!(
            std::fs::read(grader.path().join("non-ASCII-é")).unwrap(),
            b"source"
        );
        assert_eq!(
            std::fs::read_link(grader.path().join("link")).unwrap(),
            Path::new("binary")
        );
        assert_ne!(
            std::fs::metadata(grader.path().join("executable"))
                .unwrap()
                .permissions()
                .mode()
                & 0o111,
            0
        );
        assert!(!grader.path().join(".git/private-config-sentinel").exists());
        assert_eq!(
            std::fs::read(grader.path().join("ignored-private")).unwrap(),
            b"ignored image state"
        );
        // Only the tree closure is required. The snapshot's provenance commit
        // may happen to exist in the pinned image, but is never imported by pack.
        let empty = tempfile::tempdir().unwrap();
        run(
            empty.path(),
            &format!("git init -q --object-format={format}"),
        );
        restore_native(&snapshot, empty.path());
        let output = shell(empty.path())
            .arg("-c")
            .arg(format!("git cat-file -e {original_commit}"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        let applied = run(
            empty.path(),
            &crate::runs::trial::apply_script(&snapshot.tree, None),
        );
        assert_eq!(applied.stdout, b"aiperf-apply:empty\n");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn held_codec_and_stream_join_preserve_di_and_pin_original_snapshot_descriptors() {
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::runs::trial::fake::{FakeContainerState, FakeScript};
            use crate::runs::trial::{HarborWorker, LocalProvider};
            use aiperf_core::clock::Clock;
            use aiperf_core::clock::SimClock;
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let svc = worker.services(&clock);
            use crate::model::core::verification::VerificationAuthority;
            use crate::model::wire::step::identity::StepKey;
            use crate::model::wire::trial::identity::RepetitionKey;
            use crate::model::wire::trial::identity::TrialKey;
            use crate::model::wire::trial::record::VerifyRecord;
            use crate::model::wire::trial::stage::TrialStage;
            let source = repository("sha1");
            std::fs::write(source.path().join("inherited"), b"42").unwrap();
            let snapshot = capture_native(source.path());
            // Codec DATA fixture only: physical image/window admission is established
            // separately by the lifecycle controls, not by these descriptive fields.
            let mut task = crate::runs::trial::shared_tests::task(false);
            task.manifest.workdir = source.path().to_str().unwrap().into();
            let key = StepKey {
                attempt: TrialKey {
                    repetition: RepetitionKey {
                        endpoint_profile_id: "fixture".into(),
                        task_id: "codec".into(),
                        repetition_index: 0,
                    },
                    trial_index: 0,
                },
                plan_digest: "actual-private-codec-fixture".into(),
                ordinal: 0,
            };
            let patch = FrozenPatch {
                bytes: Vec::new(),
                sha256: format!("{:x}", Sha256::digest(b"")),
                base_tree: snapshot.tree.clone(),
            };
            let mut record = TrialRecord::failed(TrialStage::Freeze, "codec fixture");
            record.verification = VerifyRecord::NotRun {};
            record.verification_authority = Some(VerificationAuthority::FrozenPatch);
            record.image_id = Some("fixture-image".into());
            record.effective_workdir = Some(task.manifest.workdir.clone());
            record.base_commit = Some(snapshot.commit.clone());
            record.base_tree = Some(snapshot.tree.clone());
            record.patch = Some(patch.clone());
            record.fresh_replay = Some(FreshReplayInput {
                snapshot: snapshot.clone(),
                patch: patch_identity(&patch).unwrap(),
                source: source_observation(&task),
                ordinal: 0,
                image_id: "fixture-image".into(),
                effective_workdir: task.manifest.workdir.clone(),
            });
            let directory = tempfile::tempdir().unwrap();
            let held = File::open(directory.path()).unwrap();
            let cancellation = CancelLatch::new();
            cancellation.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
            assert!(
                super::persist_step_inputs_at(&svc, Some(&cancellation), &held, &key, &record)
                    .await
                    .is_err()
            );
            assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
            let seal = super::persist_step_inputs_at(&svc, None, &held, &key, &record)
                .await
                .unwrap();
            let expected = seal.fresh_replay.as_ref().unwrap();
            let admission = || FreshReplayAdmission {
                step: &key,
                task: &task,
                image_id: "fixture-image",
                effective_workdir: &task.manifest.workdir,
                base_commit: &snapshot.commit,
                patch: &patch,
            };
            assert!(
                super::reload_fresh_replay_at(
                    &svc,
                    Some(&cancellation),
                    &held,
                    expected,
                    admission()
                )
                .await
                .is_err()
            );
            let loaded = super::reload_fresh_replay_at(&svc, None, &held, expected, admission())
                .await
                .unwrap();
            assert_eq!(loaded.snapshot.identity, snapshot.identity);
            let mut swapped = record.clone();
            let swapped_patch = swapped.patch.as_mut().unwrap();
            swapped_patch
                .bytes
                .extend_from_slice(b"foreign delta with the same Bi");
            swapped_patch.sha256 = format!("{:x}", Sha256::digest(&swapped_patch.bytes));
            assert!(loaded.check_record(&swapped).is_err());
            assert_eq!(
                std::fs::read(directory.path().join("patch.diff")).unwrap(),
                patch.bytes
            );
            let file = File::open(
                directory
                    .path()
                    .join(crate::model::wire::fresh_replay::DESCRIPTOR_PATH),
            )
            .unwrap();
            let source_observed = source_observation(&task);
            let limit = fresh_replay_descriptor_bound(
                &key,
                &source_observed,
                "fixture-image",
                &task.manifest.workdir,
            )
            .unwrap();
            let observed =
                observe_fresh_replay_descriptor(&file, file.metadata().unwrap().len(), limit)
                    .unwrap();
            assert_eq!(observed.identity(), &expected.descriptor);
            // A hostile announced length is rejected before even the first read.
            struct Unread;
            impl Read for Unread {
                fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                    panic!("over-limit descriptor was read")
                }
            }
            assert!(observe_fresh_replay_descriptor(Unread, u64::MAX, limit).is_err());
            let mut expanded = observed.descriptor().clone();
            // RepetitionKey decoding validates task_id as a single safe segment:
            // quotes/Unicode are valid; backslashes/control characters are not.
            expanded.step.attempt.repetition.task_id = "\"東京🦀".repeat(20_000);
            expanded.source.name = "member🦀".repeat(20_000);
            expanded.image_id = "image".repeat(20_000);
            expanded.effective_workdir = "/東京\\\n".repeat(20_000);
            expanded.base_commit = "f".repeat(64);
            expanded.base_tree = "f".repeat(64);
            expanded.patch.length = u64::MAX;
            expanded.baseline.length = u64::MAX;
            expanded.patch.sha256 = [255; 32];
            expanded.baseline.sha256 = [255; 32];
            expanded.object_format = GitObjectFormat::Sha256;
            let expanded_limit = fresh_replay_descriptor_bound(
                &expanded.step,
                &expanded.source,
                &expanded.image_id,
                &expanded.effective_workdir,
            )
            .unwrap();
            expanded.step.attempt.repetition.validate().unwrap();
            let bytes = serde_json::to_vec(&expanded).unwrap();
            assert!(bytes.len() > 4096);
            // Isolate nested wire admission from allocation/length/canonical
            // gates; publicly mutable invalid keys can serialize but not decode.
            assert_eq!(
                serde_json::from_slice::<crate::model::wire::fresh_replay::FreshReplayDescriptor>(
                    &bytes
                )
                .unwrap(),
                expanded
            );
            observe_fresh_replay_descriptor(
                Fragmented(&bytes[..]),
                bytes.len() as u64,
                expanded_limit,
            )
            .unwrap_or_else(|error| {
                panic!(
                    "valid descriptor length {} under {expanded_limit:?}: {error}",
                    bytes.len()
                )
            });
            let mut invalid_key = expanded.clone();
            invalid_key.step.attempt.repetition.task_id = "\"\\\n東京".repeat(20_000);
            assert!(invalid_key.step.attempt.repetition.validate().is_err());
            let invalid_bytes = serde_json::to_vec(&invalid_key).unwrap();
            let invalid_wire = serde_json::from_slice::<
                crate::model::wire::fresh_replay::FreshReplayDescriptor,
            >(&invalid_bytes)
            .unwrap_err();
            assert!(
                invalid_wire
                    .to_string()
                    .contains("task_id is not a single safe task path component")
            );
            let invalid_limit = fresh_replay_descriptor_bound(
                &invalid_key.step,
                &invalid_key.source,
                &invalid_key.image_id,
                &invalid_key.effective_workdir,
            )
            .unwrap();
            assert!(
                observe_fresh_replay_descriptor(
                    Fragmented(&invalid_bytes[..]),
                    invalid_bytes.len() as u64,
                    invalid_limit
                )
                .is_err()
            );
            // Neither alternate whitespace nor alternate JSON string escapes are the
            // private v1 canonical byte format, even below the original scope bound.
            let canonical = serde_json::to_vec(observed.descriptor()).unwrap();
            let mut padded = canonical.clone();
            padded.push(b' ');
            assert!(
                observe_fresh_replay_descriptor(&padded[..], padded.len() as u64, limit).is_err()
            );
            let escaped = String::from_utf8(canonical)
                .unwrap()
                .replacen("fixture-image", "fixture-\\u0069mage", 1)
                .into_bytes();
            assert!(
                observe_fresh_replay_descriptor(&escaped[..], escaped.len() as u64, limit).is_err()
            );
            let patch_observed = patch_identity(&patch).unwrap();
            validate_fresh_replay_observation(
                &observed,
                expected,
                FreshReplayExpectation {
                    step: &key,
                    source: &source_observed,
                    image_id: "fixture-image",
                    effective_workdir: &task.manifest.workdir,
                    base_commit: &snapshot.commit,
                    base_tree: &snapshot.tree,
                    patch: &patch_observed,
                },
            )
            .unwrap();
            let file = File::open(
                directory
                    .path()
                    .join(crate::model::wire::fresh_replay::SNAPSHOT_PATH),
            )
            .unwrap();
            validate_fresh_replay_snapshot(Fragmented(&file), &observed).unwrap();
            let mut wrong = expected.clone();
            wrong.descriptor.sha256[0] ^= 1;
            assert!(
                super::reload_fresh_replay_at(&svc, None, &held, &wrong, admission())
                    .await
                    .is_err()
            );
            let mut foreign_key = key.clone();
            foreign_key.attempt.trial_index += 1;
            assert!(
                super::reload_fresh_replay_at(
                    &svc,
                    None,
                    &held,
                    expected,
                    FreshReplayAdmission {
                        step: &foreign_key,
                        ..admission()
                    }
                )
                .await
                .is_err()
            );
            assert!(
                super::reload_fresh_replay_at(
                    &svc,
                    None,
                    &held,
                    expected,
                    FreshReplayAdmission {
                        effective_workdir: "/foreign",
                        ..admission()
                    }
                )
                .await
                .is_err()
            );
            assert!(
                super::reload_fresh_replay_at(
                    &svc,
                    None,
                    &held,
                    expected,
                    FreshReplayAdmission {
                        image_id: "foreign-image",
                        ..admission()
                    }
                )
                .await
                .is_err()
            );
            let retained = directory
                .path()
                .join(crate::model::wire::fresh_replay::SNAPSHOT_PATH);
            std::fs::rename(&retained, retained.with_extension("original")).unwrap();
            std::fs::write(&retained, b"replacement is not the original payload").unwrap();
            assert!(
                super::reload_fresh_replay_at(&svc, None, &held, expected, admission())
                    .await
                    .is_err()
            );
            loaded.snapshot.validate().unwrap();
            drop(source);
            let independent = repository("sha1");
            restore_native(&loaded.snapshot, independent.path());
            assert_eq!(
                std::fs::read(independent.path().join("inherited")).unwrap(),
                b"42"
            );
            assert_eq!(record.patch.unwrap(), patch);
            assert_eq!(record.base_tree.as_deref(), Some(snapshot.tree.as_str()));
            // Exercise the exact helper used by capture/restore and both public codecs:
            // the original latch must return while supervised blocking work is held,
            // and the actual worker reaper must join its checkpoint-driven cleanup.
            let active = CancelLatch::new();
            let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let worker_finished = finished.clone();
            let (started, observed) = tokio::sync::oneshot::channel();
            let work = super::supervised_io(&svc, Some(&active), move || {
                started.send(()).unwrap();
                while crate::runs::trial::artifact::io::checkpoint().is_ok() {
                    std::thread::yield_now();
                }
                worker_finished.store(true, std::sync::atomic::Ordering::Release);
                Err::<(), _>("actual blocking I/O cancelled".into())
            });
            let cancel = async {
                observed.await.unwrap();
                active.fire(aiperf_core::model::agent::cancel::CancelSource::Operator);
            };
            let (result, ()) = tokio::join!(work, cancel);
            assert!(result.is_err());
            svc.reaper.drain().await;
            assert!(finished.load(std::sync::atomic::Ordering::Acquire));
            assert!(
                state
                    .log()
                    .iter()
                    .all(|entry| !entry.starts_with("create:"))
            );
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

struct Fragmented<R>(R);

impl<R: Read> Read for Fragmented<R> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        let count = bytes.len().min(3);
        self.0.read(&mut bytes[..count])
    }
}

#[test]
fn nonextracting_stream_uses_same_parser_and_rejects_extra_or_missing_bytes() {
    let source = repository("sha1");
    let snapshot = capture_native(source.path());
    let reader = || ArtifactReader::from_held(&snapshot.payload, snapshot.identity.length).unwrap();
    let observed = SnapshotMetadata::read(Fragmented(reader()), &snapshot.identity).unwrap();
    assert_eq!(observed.commit, snapshot.commit);
    assert_eq!(observed.tree, snapshot.tree);
    assert_eq!(observed.object_format, snapshot.object_format);
    assert_eq!(observed.pack_offset, snapshot.pack_offset);
    assert_eq!(observed.pack, snapshot.pack);
    assert!(
        SnapshotMetadata::read(
            reader().chain(io::Cursor::new(b"extra")),
            &snapshot.identity
        )
        .is_err()
    );
    let mut longer = snapshot.identity.clone();
    longer.length += 1;
    assert!(SnapshotMetadata::read(reader(), &longer).is_err());
    let mut wrong = snapshot.identity.clone();
    wrong.sha256[31] ^= 1;
    assert!(SnapshotMetadata::read(reader(), &wrong).is_err());
}

#[test]
fn held_snapshot_rejects_changed_bytes_and_independent_readers_keep_their_offsets() {
    let source = repository("sha1");
    let snapshot = capture_native(source.path());
    let mut one = snapshot.pack_reader().unwrap();
    let mut two = snapshot.pack_reader().unwrap();
    let mut prefix = [0_u8; 4];
    one.read_exact(&mut prefix).unwrap();
    assert_eq!(&prefix, b"PACK");
    two.read_exact(&mut prefix).unwrap();
    assert_eq!(&prefix, b"PACK");
    let file = tempfile::tempfile().unwrap();
    let mut output = &file;
    io::copy(
        &mut ArtifactReader::from_held(&snapshot.payload, snapshot.identity.length).unwrap(),
        &mut output,
    )
    .unwrap();
    let mut wrong = snapshot.identity.clone();
    wrong.sha256[0] ^= 1;
    assert!(BaselineSnapshot::from_held(Arc::new(file), wrong).is_err());
    let file = tempfile::tempfile().unwrap();
    (&file).write_all(b"not a snapshot").unwrap();
    let identity =
        identify(ArtifactReader::from_held(&file, file.metadata().unwrap().len()).unwrap())
            .unwrap();
    assert!(BaselineSnapshot::from_held(Arc::new(file), identity).is_err());
}
