// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rooted selected-output scratch and streaming-publication regressions.

use super::*;

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_MARKER_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn entries(path: &Path) -> Vec<PathBuf> {
    let mut entries = std::fs::read_dir(path)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    entries.sort();
    entries
}

#[cfg(target_os = "linux")]
struct InjectErrnos;

#[cfg(target_os = "linux")]
impl InjectErrnos {
    fn new(errors: [i32; 3]) -> Self {
        INJECT_ERRNOS.with(|injected| injected.set(errors));
        Self
    }
}

#[cfg(target_os = "linux")]
impl Drop for InjectErrnos {
    fn drop(&mut self) {
        INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
    }
}

#[test]
fn streamed_publication_preserves_chunked_bytes_and_existing_destination() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let bytes = b"{\"text\":\"\xe2\x98\x83\",\"nul\":\"\\u0000\"}\n";
    let relative = Path::new("nested/outputs.json");
    let mut calls = 0;
    let published = root
        .publish_artifact_stream(relative, |writer| {
            calls += 1;
            for chunk in bytes.chunks(1) {
                writer.write_all(chunk)?;
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(std::fs::read(&published).unwrap(), bytes);
    assert!(
        root.publish_artifact_stream(relative, |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .is_err()
    );
    assert_eq!(std::fs::read(&published).unwrap(), bytes);
    let native = root
        .publish_artifact(Path::new("native.bin"), bytes)
        .unwrap();
    assert_eq!(std::fs::read(native).unwrap(), bytes);
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn streamed_producer_error_never_publishes_partial_json_or_readiness() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let error = root
        .publish_artifact_stream(Path::new("outputs.json"), |writer| {
            writer.write_all(b"{\"data\":[")?;
            Err(std::io::Error::from(std::io::ErrorKind::StorageFull).into())
        })
        .unwrap_err();
    assert_eq!(
        error.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::StorageFull
    );
    assert!(!root.path().join("outputs.json").exists());
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn streamed_file_sync_failure_never_publishes() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    FAIL_STREAM_SYNC.with(|fail| fail.set(true));
    let result = root.publish_artifact_stream(Path::new("outputs.json"), |writer| {
        writer.write_all(b"complete bytes")?;
        Ok(())
    });
    FAIL_STREAM_SYNC.with(|fail| fail.set(false));
    assert!(format!("{:#}", result.unwrap_err()).contains("sync failure"));
    assert!(!root.path().join("outputs.json").exists());
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn streamed_directory_sync_failure_reports_uncertain_publication_without_cleanup() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    FAIL_SYNC_DIRECTORY.store(true, std::sync::atomic::Ordering::SeqCst);
    let result = root.publish_artifact_stream(Path::new("outputs.json"), |writer| {
        writer.write_all(b"complete bytes")?;
        Ok(())
    });
    FAIL_SYNC_DIRECTORY.store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(format!("{:#}", result.unwrap_err()).contains("durability unknown"));
    assert_eq!(
        std::fs::read(root.path().join("outputs.json")).unwrap(),
        b"complete bytes"
    );
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn selected_publication_retains_uncertainty_after_directory_sync_failure() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::selected_publication_retains_uncertainty_after_directory_sync_failure"
        ),
        &[],
    ) {
        return;
    }
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let publication = SelectedPublicationState::new();
    FAIL_SYNC_DIRECTORY.store(true, std::sync::atomic::Ordering::SeqCst);
    let result =
        root.publish_selected_artifact_stream(Path::new("outputs.json"), &publication, |writer| {
            writer.write_all(b"complete bytes")?;
            Ok(())
        });
    FAIL_SYNC_DIRECTORY.store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(result.is_err());
    assert_eq!(publication.status(), SelectedPublicationStatus::Uncertain);
    assert_eq!(publication.revoke(), PublicationAbort::CommitAlreadyStarted);
    assert_eq!(
        std::fs::read(root.path().join("outputs.json")).unwrap(),
        b"complete bytes"
    );
}

#[test]
fn selected_serialization_failure_never_authorizes_installation() {
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let publication = SelectedPublicationState::new();
    let result =
        root.publish_selected_artifact_stream(Path::new("outputs.json"), &publication, |writer| {
            writer.write_all(b"partial")?;
            anyhow::bail!("injected serialization error")
        });
    assert!(result.is_err());
    assert_eq!(publication.status(), SelectedPublicationStatus::Failed);
    assert!(!root.path().join("outputs.json").exists());
}

#[test]
fn reserved_scratch_targets_fail_before_creation_or_producer_invocation() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    for relative in [
        ".aiperf_selected_outputs.00000000-0000-0000-0000-000000000001.tmp",
        "missing/.aiperf_selected_outputs.authored.tmp",
        ".aiperf_selected_outputs..tmp",
        ".aiperf_selected_outputs.tmp",
    ] {
        let relative = Path::new(relative);
        let error = root.ensure_artifact_available(relative).unwrap_err();
        assert!(error.to_string().contains("reserved"));
        assert!(root.publish_artifact(relative, b"authored").is_err());
        let mut called = false;
        assert!(
            root.publish_artifact_stream(relative, |_| {
                called = true;
                Ok(())
            })
            .is_err()
        );
        assert!(!called);
        assert!(entries(root.path()).is_empty());
    }
    for relative in ["", "../outside", "missing/../../outside"] {
        let mut called = false;
        assert!(
            root.publish_artifact_stream(Path::new(relative), |_| {
                called = true;
                Ok(())
            })
            .is_err()
        );
        assert!(!called);
        assert!(entries(root.path()).is_empty());
    }
}

#[test]
fn scratch_namespace_reservation_does_not_ban_neighboring_names_or_directories() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    for relative in [
        ".aiperf_selected_outputs",
        ".aiperf_selected_outputs_tmp",
        ".aiperf_selected_outputs.authored.TMP",
        ".aiperf_selected_outputs.authored.tmp.json",
        "aiperf_selected_outputs.authored.tmp",
        ".aiperf_selected_outputs.authored.tmp/outputs.json",
        "ordinary.tmp",
    ] {
        let relative = Path::new(relative);
        root.ensure_artifact_available(relative).unwrap();
        let path = root
            .publish_artifact_stream(relative, |writer| {
                writer.write_all(b"authored bytes")?;
                Ok(())
            })
            .unwrap();
        assert_eq!(std::fs::read(path).unwrap(), b"authored bytes");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn streamed_fallbacks_copy_more_than_one_buffer_without_replaying_producer() {
    let _guard = lock();
    let bytes = (0..(3 * 64 * 1024 + 17))
        .map(|i| (i % 251) as u8)
        .collect::<Vec<_>>();
    for errors in [
        [libc::EOPNOTSUPP, 0, 0],
        [libc::EISDIR, 0, 0],
        [libc::EINVAL, 0, 0],
        [libc::ENOSYS, 0, 0],
        [0, libc::ENOENT, 0],
        [0, libc::EPERM, 0],
        [0, libc::EPERM, libc::EACCES],
    ] {
        let directory = tempfile::tempdir().unwrap();
        let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
        let _errors = InjectErrnos::new(errors);
        let mut calls = 0;
        let path = root
            .publish_artifact_stream(Path::new("outputs.json"), |writer| {
                calls += 1;
                for chunk in bytes.chunks(7919) {
                    writer.write_all(chunk)?;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(std::fs::read(path).unwrap(), bytes);
        let private = entries(root.path())
            .into_iter()
            .filter(|path| path.file_name().unwrap() != "outputs.json")
            .collect::<Vec<_>>();
        assert_eq!(private.len(), usize::from(errors[0] != 0 || errors[2] != 0));
        for path in private {
            let name = path.file_name().unwrap().to_str().unwrap();
            assert!(
                crate::fsio::staging_name::is_staging_name(name, "aiperf_selected_outputs"),
                "{name}"
            );
            assert_eq!(std::fs::read(path).unwrap(), bytes);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn named_producer_failure_retains_private_inode_without_publication() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let _errors = InjectErrnos::new([libc::EOPNOTSUPP, 0, 0]);
    assert!(
        root.publish_artifact_stream(Path::new("outputs.json"), |writer| {
            writer.write_all(b"partial")?;
            bail!("producer failed")
        })
        .is_err()
    );
    let private = entries(root.path());
    assert_eq!(private.len(), 1);
    assert!(
        private[0]
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with(".aiperf_selected_outputs.")
    );
    assert_eq!(std::fs::read(&private[0]).unwrap(), b"partial");
    assert!(!root.path().join("outputs.json").exists());
}

#[cfg(target_os = "linux")]
#[test]
fn unexpected_streaming_syscall_errors_do_not_downgrade() {
    let _guard = lock();
    for errors in [
        [libc::EIO, 0, 0],
        [0, libc::EIO, 0],
        [0, libc::EPERM, libc::EIO],
    ] {
        let directory = tempfile::tempdir().unwrap();
        let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
        let _errors = InjectErrnos::new(errors);
        assert!(
            root.publish_artifact_stream(Path::new("outputs.json"), |writer| {
                writer.write_all(b"owned")?;
                Ok(())
            })
            .is_err()
        );
        assert!(entries(root.path()).is_empty());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn named_stream_source_substitution_is_detected_without_deleting_foreign_bytes() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let _errors = InjectErrnos::new([libc::EOPNOTSUPP, 0, 0]);
    let result = publish_stream_at(
        &root,
        OsStr::new("outputs.json"),
        |writer| {
            writer.write_all(b"owned")?;
            Ok(())
        },
        |_, _| {
            let temporary = entries(root.path()).pop().context("missing private file")?;
            std::fs::rename(&temporary, root.path().join("retained"))?;
            std::fs::write(temporary, b"foreign")?;
            Ok(())
        },
        None,
    );
    assert!(format!("{:#}", result.unwrap_err()).contains("identity mismatch"));
    assert_eq!(
        std::fs::read(root.path().join("outputs.json")).unwrap(),
        b"foreign"
    );
    assert_eq!(
        std::fs::read(root.path().join("retained")).unwrap(),
        b"owned"
    );
    assert_eq!(entries(root.path()).len(), 3);
}

#[cfg(unix)]
#[test]
fn streamed_root_substitution_during_production_cannot_redirect_writes() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("target");
    let retained = directory.path().join("retained");
    let outside = tempfile::tempdir().unwrap();
    std::fs::write(outside.path().join("outputs.json"), b"outside sentinel").unwrap();
    let root = PreparedResultsRoot::prepare(&target).unwrap();
    let result = root.publish_artifact_stream(Path::new("nested/outputs.json"), |writer| {
        writer.write_all(b"owned")?;
        std::fs::rename(&target, &retained)?;
        std::os::unix::fs::symlink(outside.path(), &target)?;
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(
        std::fs::read(retained.join("nested/outputs.json")).unwrap(),
        b"owned"
    );
    assert_eq!(
        std::fs::read(outside.path().join("outputs.json")).unwrap(),
        b"outside sentinel"
    );
    assert_eq!(entries(outside.path()).len(), 1);
    assert!(!retained.join(READY_MARKER_NAME).exists());
}

#[cfg(unix)]
#[test]
fn streamed_parent_symlinks_and_existing_leaf_are_never_followed_or_replaced() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let sentinel = outside.path().join("sentinel");
    std::fs::write(&sentinel, b"outside sentinel").unwrap();
    std::os::unix::fs::symlink(outside.path(), root.path().join("parent")).unwrap();
    std::os::unix::fs::symlink(&sentinel, root.path().join("linked.json")).unwrap();
    let mut called = false;
    assert!(
        root.publish_artifact_stream(Path::new("parent/new.json"), |_| {
            called = true;
            Ok(())
        })
        .is_err()
    );
    assert!(!called);
    assert!(
        root.publish_artifact_stream(Path::new("linked.json"), |writer| {
            writer.write_all(b"replacement")?;
            Ok(())
        })
        .is_err()
    );
    assert!(
        std::fs::symlink_metadata(root.path().join("linked.json"))
            .unwrap()
            .is_symlink()
    );
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"outside sentinel");
    assert_eq!(entries(outside.path()).len(), 1);
}

#[cfg(target_os = "linux")]
#[test]
fn selected_scratch_named_fallback_creates_exactly_three_distinct_empty_regular_files() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let _errors = InjectErrnos::new([libc::EOPNOTSUPP, 0, 0]);
    let scratch = root.selected_scratch_files().unwrap();
    let files = entries(root.path());
    assert_eq!(files.len(), 3);
    let mut identities = std::collections::BTreeSet::new();
    for path in &files {
        let metadata = std::fs::symlink_metadata(path).unwrap();
        assert!(metadata.is_file());
        assert_eq!(metadata.len(), 0);
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        assert!(identities.insert((metadata.dev(), metadata.ino())));
        let name = path.file_name().unwrap().to_str().unwrap();
        assert!(
            crate::fsio::staging_name::is_staging_name(name, "aiperf_selected_outputs"),
            "{name}"
        );
    }
    drop(scratch);
    assert_eq!(
        entries(root.path()),
        files,
        "no mutable-name unlink on drop"
    );
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[cfg(target_os = "linux")]
#[test]
fn selected_scratch_unexpected_creation_error_is_not_downgraded() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let _errors = InjectErrnos::new([libc::EIO, 0, 0]);
    assert!(root.selected_scratch_files().is_err());
    assert!(entries(root.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn selected_scratch_rejects_replaced_root_without_creating_outside_files() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("target");
    let retained = directory.path().join("retained");
    let outside = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(&target).unwrap();
    std::fs::rename(&target, &retained).unwrap();
    std::os::unix::fs::symlink(outside.path(), &target).unwrap();
    assert!(root.selected_scratch_files().is_err());
    assert!(entries(&retained).is_empty());
    assert!(entries(outside.path()).is_empty());
}

#[cfg(target_os = "linux")]
#[test]
fn retained_payload_copy_failure_does_not_publish_the_fallback() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let (mut source, _) =
        create_named_temporary(&root.directory, root.path(), OsStr::new("source")).unwrap();
    source.write_all(b"write-only retained source").unwrap();
    source.sync_all().unwrap();
    let _errors = InjectErrnos::new([0, libc::EPERM, libc::EACCES]);
    // Force the same copy fallback used for an unpublishable unnamed inode,
    // but supply a write-only retained source to produce a deterministic read error.
    let result = publish_synced_file(
        &root,
        OsStr::new("outputs.json"),
        &source,
        None,
        || create_streamed_fallback(&root, &source),
        |_, _| Ok(()),
        None,
    );
    assert!(format!("{:#}", result.unwrap_err()).contains("read streamed results artifact"));
    assert_eq!(
        entries(root.path()).len(),
        2,
        "both private names are retained"
    );
    assert!(!root.path().join("outputs.json").exists());
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn late_destination_collision_during_streaming_preserves_foreign_bytes() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let relative = Path::new("outputs.json");
    root.ensure_artifact_available(relative).unwrap();
    let result = root.publish_artifact_stream(relative, |writer| {
        writer.write_all(b"owned")?;
        std::fs::write(root.path().join(relative), b"late foreign destination")?;
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(
        std::fs::read(root.path().join(relative)).unwrap(),
        b"late foreign destination"
    );
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[cfg(unix)]
#[test]
fn replaced_directory_identity_rejects_scratch_and_stream_before_producer() {
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("target");
    let retained = directory.path().join("retained");
    let root = PreparedResultsRoot::prepare(&target).unwrap();
    std::fs::rename(&target, &retained).unwrap();
    std::fs::create_dir(&target).unwrap();
    assert!(root.selected_scratch_files().is_err());
    let mut called = false;
    assert!(
        root.publish_artifact_stream(Path::new("outputs.json"), |_| {
            called = true;
            Ok(())
        })
        .is_err()
    );
    assert!(!called);
    assert!(entries(&target).is_empty());
    assert!(entries(&retained).is_empty());
}

/// Occupy `count` selected-output staging names starting at `from`.
#[cfg(target_os = "linux")]
fn occupy_selected_staging_names(root: &Path, from: u64, count: u64) {
    for ordinal in from..from + count {
        std::fs::write(
            root.join(crate::fsio::staging_name::staging_name(
                "aiperf_selected_outputs",
                std::process::id(),
                ordinal,
            )),
            b"foreign",
        )
        .unwrap();
    }
}

#[cfg(target_os = "linux")]
#[test]
fn named_fallback_skips_foreign_staging_names_and_never_overwrites_them() {
    use crate::fsio::staging_name::{force_ordinals_from, staging_name};
    const START: u64 = 4_000;
    const COLLISIONS: u64 = 3;
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    occupy_selected_staging_names(root.path(), START, COLLISIONS);
    let forced = force_ordinals_from(START);
    let _errors = InjectErrnos::new([libc::EOPNOTSUPP, 0, 0]);
    assert!(
        root.publish_artifact_stream(Path::new("outputs.json"), |writer| {
            writer.write_all(b"partial")?;
            bail!("producer failed")
        })
        .is_err()
    );
    // Three occupied candidates were tried, then the fourth name was claimed.
    assert_eq!(forced.next_ordinal(), START + COLLISIONS + 1);
    for ordinal in START..START + COLLISIONS {
        let name = staging_name("aiperf_selected_outputs", std::process::id(), ordinal);
        assert_eq!(std::fs::read(root.path().join(name)).unwrap(), b"foreign");
    }
    let winner = root.path().join(staging_name(
        "aiperf_selected_outputs",
        std::process::id(),
        START + COLLISIONS,
    ));
    assert_eq!(std::fs::read(winner).unwrap(), b"partial");
    assert_eq!(entries(root.path()).len() as u64, COLLISIONS + 1);
    assert!(!root.path().join("outputs.json").exists());
}

#[cfg(target_os = "linux")]
#[test]
fn named_fallback_reports_exhausted_staging_names_without_publishing() {
    use crate::fsio::staging_name::{MAX_STAGING_ATTEMPTS, force_ordinals_from};
    const START: u64 = 40_000;
    let _guard = lock();
    let directory = tempfile::tempdir().unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    occupy_selected_staging_names(root.path(), START, u64::from(MAX_STAGING_ATTEMPTS));
    let _forced = force_ordinals_from(START);
    let _errors = InjectErrnos::new([libc::EOPNOTSUPP, 0, 0]);
    let mut called = false;
    let error = root
        .publish_artifact_stream(Path::new("outputs.json"), |_| {
            called = true;
            Ok(())
        })
        .unwrap_err();
    assert!(!called, "the producer must not run without a staging inode");
    assert!(
        format!("{error:#}").contains("no free staging name"),
        "{error:#}"
    );
    assert!(!root.path().join("outputs.json").exists());
    let remaining = entries(root.path());
    assert_eq!(remaining.len() as u32, MAX_STAGING_ATTEMPTS);
    for path in remaining {
        assert_eq!(std::fs::read(path).unwrap(), b"foreign");
    }
}
