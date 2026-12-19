// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tests for the parent module.

use super::*;
use std::io::Write;
use std::sync::atomic::Ordering;

fn lock() -> std::sync::MutexGuard<'static, ()> {
    TEST_MARKER_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn temporary_directory() -> tempfile::TempDir {
    tempfile::tempdir().unwrap()
}

fn successful_attestation() -> ResultsReadyAttestation<'static> {
    ResultsReadyAttestation {
        outcome: crate::protocol::runner_v2::RunOutcomeV2::Succeeded,
        terminal_error: None,
        failed_exporters: &[],
    }
}

fn commit_ready_marker(path: &Path) -> Result<PathBuf> {
    PreparedResultsRoot::prepare(path)?.commit_ready_marker(successful_attestation())
}

fn commit_partial_ready_marker(
    path: &Path,
    failures: &[String],
    cancelled: bool,
) -> Result<PathBuf> {
    PreparedResultsRoot::prepare(path)?.commit_partial_ready_marker(failures, cancelled)
}

fn commit_marker(
    path: &Path,
    failures: &[String],
    cancelled: bool,
    partial: bool,
) -> Result<PathBuf> {
    let (phase, error) = if cancelled {
        ("Cancelled", None)
    } else if partial {
        ("Failed", Some("results incomplete: csv"))
    } else {
        ("Succeeded", None)
    };
    super::commit_marker(
        &PreparedResultsRoot::prepare(path)?,
        failures,
        cancelled,
        partial,
        phase,
        error,
    )
}

// Only the unix-gated publication-identity tests call this helper; without
// the gate it is dead code on Windows under warnings-denied.
#[cfg(unix)]
fn commit_payload(
    path: &Path,
    payload: &[u8],
    before: impl FnOnce(&File, &File) -> Result<()>,
) -> Result<PathBuf> {
    publish_payload(&PreparedResultsRoot::prepare(path)?, payload, before)
}

#[test]
fn selected_publication_default_matches_new_open_lifecycle() {
    for publication in [
        SelectedPublicationState::new(),
        SelectedPublicationState::default(),
    ] {
        assert_eq!(publication.status(), SelectedPublicationStatus::Open);
        assert!(publication.gate.lock().unwrap().is_none());
        assert_eq!(publication.revoke(), PublicationAbort::Revoked);
        assert_eq!(publication.status(), SelectedPublicationStatus::Revoked);
        assert!(publication.authorize_commit().is_err());
    }
    for publication in [
        SelectedPublicationState::new(),
        SelectedPublicationState::default(),
    ] {
        publication.skip_empty().unwrap();
        assert_eq!(publication.status(), SelectedPublicationStatus::Skipped);
        assert!(publication.authorize_commit().is_err());
    }
}

#[test]
fn request_checkpoint_streams_then_retires_only_the_live_alias() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("custom.jsonl"), 10, 0)
        .unwrap();
    let checkpoint = directory.path().join("checkpoints/custom.jsonl");
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    live.maybe_flush(9).unwrap();
    assert_eq!(std::fs::metadata(&checkpoint).unwrap().len(), 0);
    live.maybe_flush(10).unwrap();
    assert_eq!(std::fs::read(&checkpoint).unwrap(), b"{\"row\":1}\n");
    let independent = directory.path().join("checkpoints/partial.json");
    std::fs::write(&independent, b"independent\n").unwrap();
    let receipt = live.finish().unwrap();
    assert_eq!(receipt.row_count, 1);
    let output_path = receipt.output_path.clone();
    let mut canonical = tempfile::NamedTempFile::new_in(directory.path()).unwrap();
    canonical.write_all(b"canonical\n").unwrap();
    canonical.persist(&output_path).unwrap();
    // The outer readiness owner is a separate prepared-root instance.
    PreparedResultsRoot::prepare(directory.path())
        .unwrap()
        .commit_ready_marker(successful_attestation())
        .unwrap();
    receipt.retire().unwrap();
    assert!(!checkpoint.exists());
    assert_eq!(std::fs::read(&independent).unwrap(), b"independent\n");
    assert_eq!(std::fs::read(output_path).unwrap(), b"canonical\n");
}

#[test]
fn replaced_checkpoint_alias_is_not_deleted() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    let receipt = live.finish().unwrap();
    std::fs::remove_file(&checkpoint).unwrap();
    std::fs::write(&checkpoint, b"independent replacement\n").unwrap();

    receipt.retire().unwrap();

    assert_eq!(
        std::fs::read(checkpoint).unwrap(),
        b"independent replacement\n"
    );
}

#[cfg(unix)]
#[test]
fn receipt_retirement_uses_the_original_checkpoint_directory() {
    let _guard = lock();
    let directory = temporary_directory();
    let outside = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    let receipt = live.finish().unwrap();
    let output_path = receipt.output_path.clone();
    let moved = directory.path().join("moved-checkpoints");
    std::fs::rename(directory.path().join("checkpoints"), &moved).unwrap();
    std::os::unix::fs::symlink(outside.path(), directory.path().join("checkpoints")).unwrap();
    let outside_checkpoint = outside.path().join("records.jsonl");
    std::fs::hard_link(&output_path, &outside_checkpoint).unwrap();

    receipt.retire().unwrap();

    assert!(!moved.join("records.jsonl").exists());
    assert!(outside_checkpoint.exists());
}

#[test]
fn nested_request_checkpoint_retires_explicitly_after_readiness() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("nested/records.jsonl"), 10, 0)
        .unwrap();
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    let receipt = live.finish().unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    PreparedResultsRoot::prepare(directory.path())
        .unwrap()
        .commit_ready_marker(successful_attestation())
        .unwrap();
    receipt.retire().unwrap();
    assert!(!checkpoint.exists());
}

#[test]
fn dropping_a_receipt_never_retires_the_alias_even_when_ready() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    let receipt = live.finish().unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    root.commit_ready_marker(successful_attestation()).unwrap();

    drop(receipt);

    assert!(
        checkpoint.exists(),
        "only explicit retirement removes the alias"
    );
}

#[test]
fn missing_canonical_output_does_not_block_explicit_retirement() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    let receipt = live.finish().unwrap();
    std::fs::remove_file(&receipt.output_path).unwrap();

    receipt.retire().unwrap();

    assert!(!checkpoint.exists());
}

#[test]
fn empty_request_checkpoint_is_removed_on_finish() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    assert!(checkpoint.is_file());
    live.finish().unwrap();
    assert!(!checkpoint.exists());
}

#[test]
fn empty_checkpoint_cleanup_preserves_an_independently_replaced_alias() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    for finish in [false, true] {
        let output = if finish {
            "finished.jsonl"
        } else {
            "dropped.jsonl"
        };
        let live = root
            .expose_request_checkpoint(Path::new(output), 10, 0)
            .unwrap();
        let checkpoint = directory.path().join("checkpoints").join(output);
        std::fs::remove_file(&checkpoint).unwrap();
        std::fs::write(&checkpoint, b"independent replacement\n").unwrap();

        if finish {
            live.finish().unwrap();
        } else {
            drop(live);
        }

        assert_eq!(
            std::fs::read(&checkpoint).unwrap(),
            b"independent replacement\n",
            "zero-row cleanup never unlinks another writer's inode"
        );
    }
}

/// Installs a different inode at the alias name. Called from the subtraction
/// window a check-then-unlink cleanup leaves open: identity was already proven,
/// so a name-based removal deletes this successor instead of the writer's own
/// entry.
fn install_successor(path: &Path) {
    let _ = std::fs::remove_file(path);
    std::fs::write(path, b"successor\n").unwrap();
}

#[test]
fn empty_checkpoint_cleanup_does_not_unlink_a_successor_installed_during_removal() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    set_before_alias_removal(Some(install_successor));
    let outcome = live.finish();
    set_before_alias_removal(None);
    assert!(outcome.is_ok());
    assert_eq!(
        std::fs::read(&checkpoint).unwrap(),
        b"successor\n",
        "zero-row cleanup must not unlink a successor installed after the identity check"
    );
}

#[test]
fn alias_retirement_does_not_unlink_a_successor_installed_during_removal() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let mut live = root
        .expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
        .unwrap();
    live.append(b"{\"row\":1}\n", 1, 0).unwrap();
    live.maybe_flush(10).unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    let receipt = live.finish().unwrap();
    set_before_alias_removal(Some(install_successor));
    let outcome = receipt.retire();
    set_before_alias_removal(None);
    assert!(outcome.is_ok());
    assert_eq!(
        std::fs::read(&checkpoint).unwrap(),
        b"successor\n",
        "retirement must not unlink a successor installed after the identity check"
    );
}

/// Replaces the writer's own alias entry with a foreign file, in the window
/// between the identity proof and the claim.
#[cfg(unix)]
fn swap_in_foreign_file(path: &Path) {
    let _ = std::fs::remove_file(path);
    std::fs::write(path, b"foreign\n").unwrap();
}

#[cfg(unix)]
fn swap_in_symlink(path: &Path) {
    let _ = std::fs::remove_file(path);
    std::os::unix::fs::symlink("elsewhere.jsonl", path).unwrap();
}

#[cfg(unix)]
fn swap_in_directory(path: &Path) {
    let _ = std::fs::remove_file(path);
    std::fs::create_dir(path).unwrap();
}

#[cfg(unix)]
static RESTORE_REACHED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Records that a claimed entry reached its restore: an entry that was never
/// claimed can never get here.
#[cfg(unix)]
fn note_restore_reached(_path: &Path) {
    RESTORE_REACHED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
fn assert_nothing_was_claimed() {
    assert!(
        !RESTORE_REACHED.swap(false, Ordering::SeqCst),
        "a foreign or unidentifiable alias must be left in place, never claimed and restored"
    );
}

/// A prepared root whose alias holds the writer's own file, returning the
/// `original` handle that proves identity.
#[cfg(unix)]
fn root_with_own_alias() -> (tempfile::TempDir, PreparedResultsRoot, File, PathBuf) {
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let alias = directory.path().join("records.jsonl");
    std::fs::write(&alias, b"own\n").unwrap();
    let original = File::open(&alias).unwrap();
    (directory, root, original, alias)
}

#[cfg(unix)]
fn artifact_residue(root: &Path) -> Vec<PathBuf> {
    std::fs::read_dir(root)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with(".aiperf_artifact."))
        })
        .collect()
}

#[cfg(unix)]
#[test]
fn unrestored_foreign_alias_reports_its_retained_path() {
    let _guard = lock();
    let (directory, root, original, alias) = root_with_own_alias();
    let leaf = OsStr::new("records.jsonl");
    // Identity proves out, then a foreign file takes the alias before the claim,
    // and a third writer takes the leaf again before the restore.
    set_before_alias_claim(Some(swap_in_foreign_file));
    set_before_foreign_alias_restore(Some(install_successor));

    let outcome = remove_leaf_if_original(&root.directory, root.path(), leaf, &original);

    set_before_alias_claim(None);
    set_before_foreign_alias_restore(None);
    let error = outcome.unwrap_err();
    let retained = artifact_residue(directory.path());
    assert_eq!(retained.len(), 1, "the foreign entry remains: {retained:?}");
    assert_eq!(std::fs::read(&retained[0]).unwrap(), b"foreign\n");
    assert_eq!(std::fs::read(&alias).unwrap(), b"successor\n");
    assert!(
        error.chain().any(|cause| {
            cause
                .downcast_ref::<std::io::Error>()
                .is_some_and(|error| error.kind() == std::io::ErrorKind::AlreadyExists)
        }),
        "the no-replace restore failed because a successor holds the leaf: {error:#}"
    );
    let diagnostic = format!("{error:#}");
    assert!(
        diagnostic.contains(&retained[0].display().to_string()),
        "the retained path is operator-findable: {diagnostic}"
    );
    assert!(
        diagnostic.contains(&alias.display().to_string()),
        "the destination that could not be restored is named: {diagnostic}"
    );
}

#[cfg(unix)]
#[test]
fn a_foreign_entry_at_the_alias_is_never_moved() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let original_path = directory.path().join("original.jsonl");
    std::fs::write(&original_path, b"original\n").unwrap();
    let original = File::open(original_path).unwrap();
    let leaf = OsStr::new("records.jsonl");
    let alias = directory.path().join(leaf);
    std::fs::write(&alias, b"foreign\n").unwrap();
    RESTORE_REACHED.store(false, Ordering::SeqCst);
    set_before_foreign_alias_restore(Some(note_restore_reached));

    let outcome = remove_leaf_if_original(&root.directory, root.path(), leaf, &original);

    set_before_foreign_alias_restore(None);
    outcome.expect("a foreign entry is not this writer's file");
    assert_nothing_was_claimed();

    // Not claimed, so nothing depends on being able to hard-link it back (which
    // `fs.protected_hardlinks` refuses for another user's file).
    assert_eq!(std::fs::read(&alias).unwrap(), b"foreign\n");
    assert!(artifact_residue(directory.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn a_symlink_at_the_alias_is_left_in_place() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let original_path = directory.path().join("original.jsonl");
    std::fs::write(&original_path, b"original\n").unwrap();
    let original = File::open(original_path).unwrap();
    let leaf = OsStr::new("records.jsonl");
    let alias = directory.path().join(leaf);
    std::os::unix::fs::symlink("elsewhere.jsonl", &alias).unwrap();

    RESTORE_REACHED.store(false, Ordering::SeqCst);
    set_before_foreign_alias_restore(Some(note_restore_reached));

    // The no-follow open of a symlink fails, exactly as before claiming existed.
    let outcome = remove_leaf_if_original(&root.directory, root.path(), leaf, &original);

    set_before_foreign_alias_restore(None);
    outcome.expect_err("an unidentifiable alias is reported");
    assert_nothing_was_claimed();

    assert_eq!(
        std::fs::read_link(&alias).unwrap(),
        Path::new("elsewhere.jsonl")
    );
    assert!(artifact_residue(directory.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn a_directory_at_the_alias_is_left_in_place_without_error() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let original_path = directory.path().join("original.jsonl");
    std::fs::write(&original_path, b"original\n").unwrap();
    let original = File::open(original_path).unwrap();
    let leaf = OsStr::new("records.jsonl");
    let alias = directory.path().join(leaf);
    std::fs::create_dir(&alias).unwrap();

    remove_leaf_if_original(&root.directory, root.path(), leaf, &original)
        .expect("a directory is not this writer's file, as an identity mismatch");

    assert!(alias.is_dir(), "the directory was not displaced");
    assert!(artifact_residue(directory.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn a_symlink_that_takes_the_alias_during_the_claim_window_is_restored() {
    let _guard = lock();
    let (directory, root, original, alias) = root_with_own_alias();
    let leaf = OsStr::new("records.jsonl");
    set_before_alias_claim(Some(swap_in_symlink));

    // The claim moves the symlink aside; the no-follow re-open then fails
    // (ELOOP), so it cannot be identified and must go back, not be stranded.
    let error = remove_leaf_if_original(&root.directory, root.path(), leaf, &original)
        .expect_err("an unidentifiable entry is reported");

    set_before_alias_claim(None);
    assert!(
        format!("{error:#}").contains("restored to its alias"),
        "{error:#}"
    );
    assert_eq!(
        std::fs::read_link(&alias).unwrap(),
        Path::new("elsewhere.jsonl")
    );
    assert!(artifact_residue(directory.path()).is_empty());
}

#[cfg(unix)]
#[test]
fn a_directory_that_takes_the_alias_during_the_claim_window_is_left_in_place() {
    let _guard = lock();
    let (directory, root, original, alias) = root_with_own_alias();
    let leaf = OsStr::new("records.jsonl");
    set_before_alias_claim(Some(swap_in_directory));

    // A directory cannot be renamed onto the file placeholder, so it never moves.
    let outcome = remove_leaf_if_original(&root.directory, root.path(), leaf, &original);

    set_before_alias_claim(None);
    outcome.expect("a directory is not this writer's file");
    assert!(alias.is_dir(), "the directory was not displaced");
    assert!(artifact_residue(directory.path()).is_empty());
}

#[test]
fn disabled_request_checkpoint_removes_only_the_stale_alias() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    std::fs::create_dir_all(checkpoint.parent().unwrap()).unwrap();
    std::fs::write(&checkpoint, b"stale\n").unwrap();
    root.remove_stale_request_checkpoint(Path::new("records.jsonl"))
        .unwrap();
    assert!(!checkpoint.exists());
    root.remove_stale_request_checkpoint(Path::new("other.jsonl"))
        .unwrap();
}

#[test]
fn output_reset_failure_preserves_the_stale_alias_and_old_output() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let output = directory.path().join("records.jsonl");
    let checkpoint = directory.path().join("checkpoints/records.jsonl");
    // unlinkat/remove_file rejects a directory, giving every platform a
    // deterministic output-reset failure without permission-dependent setup.
    std::fs::create_dir(&output).unwrap();
    std::fs::create_dir_all(checkpoint.parent().unwrap()).unwrap();
    std::fs::write(&checkpoint, b"stale\n").unwrap();

    assert!(
        root.expose_request_checkpoint(Path::new("records.jsonl"), 10, 0)
            .is_err()
    );

    assert!(output.is_dir(), "the old output was not reset or replaced");
    assert_eq!(
        std::fs::read(&checkpoint).unwrap(),
        b"stale\n",
        "admission failure leaves the previous recovery alias intact"
    );
}

#[test]
fn results_artifact_preflight_is_read_only_and_publication_still_refuses_collisions() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let relative = Path::new("nested/replay/failures.tsv");
    root.ensure_artifact_available(relative).unwrap();
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    for invalid in ["", "../outside", "nested/../../outside"] {
        assert!(root.ensure_artifact_available(Path::new(invalid)).is_err());
    }
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    let published = root.publish_artifact(relative, b"owned TSV").unwrap();
    let error = root.ensure_artifact_available(relative).unwrap_err();
    assert_eq!(
        error.downcast_ref::<std::io::Error>().unwrap().kind(),
        std::io::ErrorKind::AlreadyExists
    );
    assert_eq!(std::fs::read(published).unwrap(), b"owned TSV");

    let late = Path::new("late.tsv");
    root.ensure_artifact_available(late).unwrap();
    std::fs::write(root.path().join(late), b"late blocker").unwrap();
    assert!(root.publish_artifact(late, b"replacement").is_err());
    assert_eq!(
        std::fs::read(root.path().join(late)).unwrap(),
        b"late blocker"
    );
    std::fs::create_dir(root.path().join("directory.tsv")).unwrap();
    assert!(
        root.ensure_artifact_available(Path::new("directory.tsv"))
            .is_err()
    );
}

#[test]
fn prepared_root_try_clone_preserves_the_pinned_identity() {
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let cloned = root.try_clone().unwrap();
    assert_eq!(cloned.path(), root.path());
    assert!(same_identity(&root.directory, &cloned.directory).unwrap());
}

#[cfg(unix)]
#[test]
fn results_artifact_preflight_rejects_symlinks_and_special_files_without_following() {
    let _guard = lock();
    let directory = temporary_directory();
    let outside = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let sentinel = outside.path().join("sentinel");
    std::fs::write(&sentinel, b"outside sentinel").unwrap();
    std::os::unix::fs::symlink(&sentinel, root.path().join("linked.tsv")).unwrap();
    std::os::unix::fs::symlink(
        outside.path().join("missing"),
        root.path().join("dangling.tsv"),
    )
    .unwrap();
    std::os::unix::fs::symlink(outside.path(), root.path().join("parent")).unwrap();
    let fifo = CString::new(root.path().join("fifo.tsv").as_os_str().as_bytes()).unwrap();
    // SAFETY: fifo is a live NUL-terminated path in the private test directory.
    assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);
    for relative in ["linked.tsv", "dangling.tsv", "fifo.tsv", "parent/new.tsv"] {
        assert!(root.ensure_artifact_available(Path::new(relative)).is_err());
    }
    assert_eq!(std::fs::read(&sentinel).unwrap(), b"outside sentinel");
    assert_eq!(std::fs::read_dir(outside.path()).unwrap().count(), 1);
    assert!(
        std::fs::symlink_metadata(root.path().join("linked.tsv"))
            .unwrap()
            .is_symlink()
    );
    assert!(
        std::fs::symlink_metadata(root.path().join("dangling.tsv"))
            .unwrap()
            .is_symlink()
    );
}

#[test]
fn results_artifact_publication_writes_exact_bytes_and_preserves_existing_leaves() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let relative = Path::new("nested/replay/failures.tsv");
    let bytes = b"adapter\ttask_id\tclassification\tcause\nfixture\ttask\tFailed\t\0";
    let path = root.publish_artifact(relative, bytes).unwrap();
    assert!(std::fs::symlink_metadata(&path).unwrap().is_file());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert!(root.publish_artifact(relative, b"replacement").is_err());
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert!(!root.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn results_artifact_publication_rejects_relative_escape_before_creating_output() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    for relative in ["", "../outside", "nested/../../outside"] {
        assert!(
            root.publish_artifact(Path::new(relative), b"owned")
                .is_err()
        );
    }
    assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn results_artifact_publication_reuses_qualified_kernel_and_filesystem_fallbacks() {
    let _guard = lock();
    for errors in [
        [0, libc::ENOENT, 0],
        [0, libc::EPERM, 0],
        [libc::EOPNOTSUPP, 0, 0],
        [libc::EISDIR, 0, 0],
        [libc::EINVAL, 0, 0],
        [libc::ENOSYS, 0, 0],
        [0, libc::ENOENT, libc::ENOENT],
        [0, libc::EPERM, libc::EACCES],
    ] {
        let directory = temporary_directory();
        let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
        let relative = Path::new("nested/failures.tsv");
        INJECT_ERRNOS.with(|injected| injected.set(errors));
        let result = root.publish_artifact(relative, b"owned TSV");
        INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
        let path = result.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"owned TSV");
        let names = std::fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name != "failures.tsv")
            .collect::<Vec<_>>();
        assert_eq!(names.len(), usize::from(errors[0] != 0 || errors[2] != 0));
        for name in names {
            assert!(
                crate::fsio::staging_name::is_staging_name(&name, "aiperf_artifact"),
                "{name}"
            );
        }
        INJECT_ERRNOS.with(|injected| injected.set(errors));
        let collision = root.publish_artifact(relative, b"replacement");
        INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
        assert!(collision.is_err());
        assert_eq!(std::fs::read(&path).unwrap(), b"owned TSV");
        assert!(!root.path().join(READY_MARKER_NAME).exists());
    }
}

#[cfg(target_os = "linux")]
#[test]
fn results_artifact_publication_unexpected_errors_do_not_downgrade() {
    let _guard = lock();
    for errors in [
        [libc::EIO, 0, 0],
        [0, libc::EIO, 0],
        [0, libc::EPERM, libc::EIO],
    ] {
        let directory = temporary_directory();
        let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
        INJECT_ERRNOS.with(|injected| injected.set(errors));
        let result = root.publish_artifact(Path::new("failures.tsv"), b"owned");
        INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
        assert!(result.is_err());
        assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), 0);
    }
}

#[cfg(target_os = "linux")]
#[test]
fn results_artifact_named_source_substitution_is_detected_without_cleanup() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let (parent, leaf) = root
        .artifact_parent(Path::new("nested/failures.tsv"))
        .unwrap();
    INJECT_ERRNOS.with(|injected| injected.set([libc::EOPNOTSUPP, 0, 0]));
    let result = publish_payload_at(&parent, &leaf, b"owned", |_, _| {
        let source = std::fs::read_dir(parent.path())?
            .next()
            .context("missing named source")??
            .path();
        std::fs::rename(&source, parent.path().join("retained"))?;
        std::fs::write(source, b"foreign")?;
        Ok(())
    });
    INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
    assert!(result.is_err());
    assert_eq!(
        std::fs::read(parent.path().join(&leaf)).unwrap(),
        b"foreign"
    );
    assert_eq!(
        std::fs::read(parent.path().join("retained")).unwrap(),
        b"owned"
    );
    assert_eq!(std::fs::read_dir(parent.path()).unwrap().count(), 3);
}

#[cfg(unix)]
#[test]
fn results_artifact_parent_substitution_preserves_outside_bytes() {
    let _guard = lock();
    let directory = temporary_directory();
    let outside = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let (parent, leaf) = root
        .artifact_parent(Path::new("nested/failures.tsv"))
        .unwrap();
    std::fs::write(outside.path().join(&leaf), b"outside sentinel").unwrap();
    let retained = root.path().join("retained");
    let result = publish_payload_at(&parent, &leaf, b"owned", |_, _| {
        std::fs::rename(parent.path(), &retained)?;
        std::os::unix::fs::symlink(outside.path(), parent.path())?;
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(
        std::fs::read(outside.path().join(&leaf)).unwrap(),
        b"outside sentinel"
    );
    assert_eq!(std::fs::read(retained.join(&leaf)).unwrap(), b"owned");
}

#[cfg(unix)]
#[test]
fn results_artifact_publication_rejects_prepared_root_substitution() {
    let _guard = lock();
    let directory = temporary_directory();
    let target = directory.path().join("target");
    let outside = directory.path().join("outside");
    std::fs::create_dir(&outside).unwrap();
    std::fs::write(outside.join("failures.tsv"), b"outside sentinel").unwrap();
    let root = PreparedResultsRoot::prepare(&target).unwrap();
    std::fs::rename(&target, directory.path().join("retained")).unwrap();
    std::os::unix::fs::symlink(&outside, &target).unwrap();
    assert!(
        root.publish_artifact(Path::new("failures.tsv"), b"owned")
            .is_err()
    );
    assert_eq!(
        std::fs::read(outside.join("failures.tsv")).unwrap(),
        b"outside sentinel"
    );
    assert_eq!(
        std::fs::read_dir(directory.path().join("retained"))
            .unwrap()
            .count(),
        0
    );
}

#[test]
fn partial_marker_requires_failed_exporter() {
    let _guard = lock();
    let directory = temporary_directory();
    assert!(commit_partial_ready_marker(directory.path(), &[], false).is_err());
    assert!(!directory.path().join(READY_MARKER_NAME).exists());
}

#[test]
fn complete_marker_never_replaces_a_decision() {
    let _guard = lock();
    let directory = temporary_directory();
    let marker = commit_ready_marker(directory.path()).unwrap();
    let bytes = std::fs::read(&marker).unwrap();
    let payload: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        payload,
        serde_json::json!({
            "ready": true,
            "was_cancelled": false,
            "partial": false,
            "terminal_phase": "Succeeded",
        })
    );
    assert_eq!(
        bytes,
        br#"{"ready":true,"was_cancelled":false,"partial":false,"terminal_phase":"Succeeded"}"#,
        "reference marker bytes and key order"
    );
    assert!(commit_ready_marker(directory.path()).is_err());
    assert_eq!(std::fs::read(&marker).unwrap(), bytes);
}

#[test]
fn sync_failure_marks_durability_error_and_preserves_the_inode() {
    let _guard = lock();
    for partial in [false, true] {
        let directory = temporary_directory();
        let failures = ["csv".to_owned()];
        FAIL_SYNC_DIRECTORY.store(true, Ordering::SeqCst);
        let result = commit_marker(
            directory.path(),
            if partial { &failures } else { &[] },
            false,
            partial,
        );
        FAIL_SYNC_DIRECTORY.store(false, Ordering::SeqCst);
        let error = result.unwrap_err();
        assert!(
            error
                .downcast_ref::<ResultsArtifactDurabilityError>()
                .is_some(),
            "only directory sync may degrade an installed attestation"
        );
        assert!(
            error
                .downcast_ref::<ResultsArtifactPostPublicationError>()
                .is_none()
        );
        assert!(error.to_string().contains("durability unknown"));
        let payload: serde_json::Value = serde_json::from_slice(
            &std::fs::read(directory.path().join(READY_MARKER_NAME)).unwrap(),
        )
        .unwrap();
        assert_eq!(payload["partial"], partial);
        assert_eq!(
            payload["terminal_phase"],
            if partial { "Failed" } else { "Succeeded" }
        );
    }
}

#[test]
fn partial_marker_is_sorted_and_identity_verified() {
    let _guard = lock();
    let directory = temporary_directory();
    let marker = commit_partial_ready_marker(
        directory.path(),
        &["csv".to_owned(), "json".to_owned(), "csv".to_owned()],
        false,
    )
    .unwrap();
    let payload: serde_json::Value =
        serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
    assert_eq!(payload["ready"], true);
    assert_eq!(payload["partial"], true);
    assert_eq!(payload["was_cancelled"], false);
    assert_eq!(
        payload["failed_exporters"],
        serde_json::json!(["csv", "json"])
    );
}

#[test]
fn cancelled_partial_marker_preserves_export_failure_and_cancellation() {
    let _guard = lock();
    let directory = temporary_directory();
    let marker = commit_partial_ready_marker(directory.path(), &["csv".to_owned()], true).unwrap();
    let payload: serde_json::Value =
        serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
    assert_eq!(payload["was_cancelled"], true);
    assert_eq!(payload["terminal_phase"], "Cancelled");
    assert!(
        payload.get("terminal_error").is_none(),
        "a cancellation carries no terminal error"
    );
    assert_eq!(payload["failed_exporters"], serde_json::json!(["csv"]));
}

/// The marker carries the run's real terminal outcome, so a disk-only
/// reconcile can attest a success instead of labelling every ordinary run
/// `Unknown`. Each publication point states the outcome it reached.
#[test]
fn marker_attests_the_terminal_outcome_it_reached() {
    /// `(label, cancelled, failed exporters, expected phase, expected error)`.
    type MarkerCase<'a> = (&'a str, bool, &'a [&'a str], &'a str, Option<&'a str>);
    let _guard = lock();
    let cases: [MarkerCase<'_>; 3] = [
        ("complete", false, &[], "Succeeded", None),
        (
            "failed",
            false,
            &["csv", "json"],
            "Failed",
            Some("results incomplete: csv, json"),
        ),
        ("cancelled", true, &["csv"], "Cancelled", None),
    ];
    for (label, cancelled, failures, phase, error) in cases {
        let directory = temporary_directory();
        let failures = failures
            .iter()
            .map(|name| (*name).to_owned())
            .collect::<Vec<_>>();
        let marker = if failures.is_empty() {
            commit_ready_marker(directory.path()).unwrap()
        } else {
            commit_partial_ready_marker(directory.path(), &failures, cancelled).unwrap()
        };
        let payload: serde_json::Value =
            serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
        assert_eq!(payload["terminal_phase"], phase, "{label}");
        assert_eq!(
            payload
                .get("terminal_error")
                .and_then(|value| value.as_str()),
            error,
            "{label}"
        );
        assert_eq!(payload["ready"], true, "{label}");
    }

    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let marker = root
        .commit_ready_marker(ResultsReadyAttestation {
            outcome: crate::protocol::runner_v2::RunOutcomeV2::Failed,
            terminal_error: Some("request threshold failed"),
            failed_exporters: &[],
        })
        .unwrap();
    let payload: serde_json::Value =
        serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
    assert_eq!(payload["terminal_phase"], "Failed");
    assert_eq!(payload["terminal_error"], "request threshold failed");
    assert_eq!(payload["partial"], false);
}

#[test]
fn existing_marker_is_not_replaced() {
    let _guard = lock();
    let directory = temporary_directory();
    std::fs::write(
        directory.path().join(READY_MARKER_NAME),
        br#"{"ready":true}"#,
    )
    .unwrap();
    assert!(commit_partial_ready_marker(directory.path(), &["csv".to_owned()], false).is_err());
    assert_eq!(
        std::fs::read(directory.path().join(READY_MARKER_NAME)).unwrap(),
        br#"{"ready":true}"#
    );
}

#[test]
fn foreign_destination_identity_is_rejected_without_cleanup() {
    let _guard = lock();
    let directory = temporary_directory();
    let source_path = directory.path().join("source.tmp");
    let source = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&source_path)
        .unwrap();
    // Simulate a pathname link that published a replacement rather than the
    // still-open source. This verifier is shared by every platform path.
    std::fs::write(directory.path().join(READY_MARKER_NAME), b"foreign").unwrap();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    assert!(
        verify_destination(
            &root.directory,
            &source,
            root.path(),
            OsStr::new(READY_MARKER_NAME)
        )
        .is_err()
    );
    assert_eq!(
        std::fs::read(directory.path().join(READY_MARKER_NAME)).unwrap(),
        b"foreign"
    );
    assert!(source_path.exists());
}

#[cfg(target_os = "linux")]
#[test]
fn unnamed_source_cannot_be_substituted_by_a_temporary_leaf() {
    let _guard = lock();
    let directory = temporary_directory();
    let hostile = directory
        .path()
        .join(format!(".{READY_MARKER_NAME}.{}.tmp", std::process::id()));
    let marker = commit_payload(directory.path(), br#"{"ready":true}"#, |_, source| {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(source.metadata()?.nlink(), 0);
        std::fs::write(&hostile, b"foreign source replacement")?;
        Ok(())
    })
    .unwrap();
    assert_eq!(std::fs::read(marker).unwrap(), br#"{"ready":true}"#);
    assert_eq!(
        std::fs::read(hostile).unwrap(),
        b"foreign source replacement"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn injected_kernel_and_filesystem_fallbacks_preserve_complete_and_partial_decisions() {
    let _guard = lock();
    for errors in [
        [0, libc::ENOENT, 0],
        [0, libc::EPERM, 0],
        [libc::EOPNOTSUPP, 0, 0],
        [libc::EISDIR, 0, 0],
        [0, libc::ENOENT, libc::ENOENT],
        [0, libc::EPERM, libc::EACCES],
    ] {
        for partial in [false, true] {
            let directory = temporary_directory();
            INJECT_ERRNOS.with(|injected| injected.set(errors));
            let failures = ["csv".to_owned()];
            let result = commit_marker(
                directory.path(),
                if partial { &failures } else { &[] },
                partial,
                partial,
            );
            INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
            let marker = result.unwrap();
            let names = std::fs::read_dir(directory.path())
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .filter(|name| name != READY_MARKER_NAME)
                .collect::<Vec<_>>();
            assert_eq!(names.len(), usize::from(errors[0] != 0 || errors[2] != 0));
            for name in names {
                assert!(
                    crate::fsio::staging_name::is_staging_name(&name, READY_MARKER_NAME),
                    "{name}"
                );
            }
            let bytes = std::fs::read(&marker).unwrap();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["partial"], partial);
            assert_eq!(value["was_cancelled"], partial);
            assert_eq!(
                value["failed_exporters"],
                // Omitted (reads as null) when no exporter failed.
                if partial {
                    serde_json::json!(["csv"])
                } else {
                    serde_json::Value::Null
                }
            );
            INJECT_ERRNOS.with(|injected| injected.set(errors));
            let collision = commit_ready_marker(directory.path());
            INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
            assert!(collision.is_err());
            assert_eq!(std::fs::read(marker).unwrap(), bytes);
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn unexpected_descriptor_error_does_not_downgrade_publication() {
    let _guard = lock();
    let directory = temporary_directory();
    INJECT_ERRNOS.with(|injected| injected.set([0, libc::EIO, 0]));
    let result = commit_ready_marker(directory.path());
    INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
    assert!(result.is_err());
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}

#[cfg(target_os = "linux")]
#[test]
fn named_fallback_detects_source_substitution_without_deleting_foreign_bytes() {
    let _guard = lock();
    let directory = temporary_directory();
    INJECT_ERRNOS.with(|injected| injected.set([libc::EOPNOTSUPP, 0, 0]));
    let result = commit_payload(directory.path(), b"owned", |_, _| {
        let source = std::fs::read_dir(directory.path())?
            .next()
            .context("missing named source")??
            .path();
        std::fs::rename(&source, directory.path().join("retained"))?;
        std::fs::write(source, b"foreign")?;
        Ok(())
    });
    INJECT_ERRNOS.with(|injected| injected.set([0; 3]));
    let error = result.unwrap_err();
    assert!(
        error
            .downcast_ref::<ResultsArtifactPostPublicationError>()
            .is_some()
    );
    assert!(
        error
            .downcast_ref::<ResultsArtifactDurabilityError>()
            .is_none()
    );
    assert_eq!(
        std::fs::read(directory.path().join(READY_MARKER_NAME)).unwrap(),
        b"foreign"
    );
    assert_eq!(
        std::fs::read(directory.path().join("retained")).unwrap(),
        b"owned"
    );
}

#[cfg(unix)]
#[test]
fn ancestor_substitution_cannot_redirect_publication_or_cleanup() {
    use std::os::unix::fs::symlink;
    let _guard = lock();
    let parent = temporary_directory();
    let root = parent.path().join("artifacts");
    let retained = parent.path().join("retained");
    let foreign = parent.path().join("foreign");
    std::fs::create_dir(&root).unwrap();
    std::fs::create_dir(&foreign).unwrap();
    std::fs::write(foreign.join(READY_MARKER_NAME), b"foreign decision").unwrap();
    let result = commit_payload(&root, br#"{"ready":true}"#, |_, _| {
        std::fs::rename(&root, &retained)?;
        symlink(&foreign, &root)?;
        Ok(())
    });
    let error = result.unwrap_err();
    assert!(
        error
            .downcast_ref::<ResultsArtifactPostPublicationError>()
            .is_some()
    );
    assert!(
        error
            .downcast_ref::<ResultsArtifactDurabilityError>()
            .is_none()
    );
    assert_eq!(
        std::fs::read(foreign.join(READY_MARKER_NAME)).unwrap(),
        b"foreign decision"
    );
    assert_eq!(
        std::fs::read(retained.join(READY_MARKER_NAME)).unwrap(),
        br#"{"ready":true}"#
    );
}

#[cfg(unix)]
#[test]
fn authored_ancestor_alias_resolves_before_missing_directories_are_created() {
    use std::os::unix::fs::symlink;
    let _guard = lock();
    let parent = temporary_directory();
    let actual = parent.path().join("actual");
    std::fs::create_dir(&actual).unwrap();
    symlink(&actual, parent.path().join("alias")).unwrap();
    let root = PreparedResultsRoot::prepare(&parent.path().join("alias/nested/run")).unwrap();
    assert_eq!(
        root.path(),
        std::fs::canonicalize(actual.join("nested/run")).unwrap()
    );
    let marker = root.commit_ready_marker(successful_attestation()).unwrap();
    assert!(marker.is_file());
}

#[cfg(target_os = "linux")]
#[test]
fn search_only_ancestor_does_not_need_read_permission() {
    use std::os::unix::fs::PermissionsExt;
    let _guard = lock();
    let parent = temporary_directory();
    let search_only = parent.path().join("search-only");
    std::fs::create_dir_all(search_only.join("run")).unwrap();
    std::fs::set_permissions(&search_only, std::fs::Permissions::from_mode(0o111)).unwrap();
    let result = PreparedResultsRoot::prepare(&search_only.join("run"))
        .and_then(|root| root.commit_ready_marker(successful_attestation()));
    std::fs::set_permissions(&search_only, std::fs::Permissions::from_mode(0o700)).unwrap();
    assert!(result.unwrap().is_file());
}

#[test]
fn invalid_root_is_rejected_during_preparation() {
    let _guard = lock();
    let parent = temporary_directory();
    let blocker = parent.path().join("file");
    std::fs::write(&blocker, b"foreign").unwrap();
    assert!(PreparedResultsRoot::prepare(&blocker.join("run")).is_err());
    assert_eq!(std::fs::read(blocker).unwrap(), b"foreign");
}

#[cfg(unix)]
#[test]
fn canonical_target_substitution_after_preparation_is_rejected() {
    use std::os::unix::fs::symlink;
    let _guard = lock();
    let parent = temporary_directory();
    let target = parent.path().join("target");
    let retained = parent.path().join("retained");
    let foreign = parent.path().join("foreign");
    std::fs::create_dir(&target).unwrap();
    std::fs::create_dir(&foreign).unwrap();
    let root = PreparedResultsRoot::prepare(&target).unwrap();
    std::fs::rename(&target, &retained).unwrap();
    symlink(&foreign, &target).unwrap();
    let error = root
        .commit_ready_marker(successful_attestation())
        .unwrap_err();
    assert!(
        error
            .downcast_ref::<ResultsArtifactPostPublicationError>()
            .is_some()
    );
    assert!(
        error
            .downcast_ref::<ResultsArtifactDurabilityError>()
            .is_none()
    );
    assert!(retained.join(READY_MARKER_NAME).is_file());
    assert_eq!(std::fs::read_dir(foreign).unwrap().count(), 0);
}

/// Material worker-group loss publishes readiness as FAILED: the marker carries
/// `terminal_phase`/`terminal_error` in the sidecar owner's key order and stays
/// `partial`, so a consumer serves the surviving artifacts without reading the
/// run as a clean completion.
#[test]
fn failed_ready_marker_carries_terminal_phase_error_and_failed_exporters() {
    let _guard = lock();
    let directory = temporary_directory();
    let marker = PreparedResultsRoot::prepare(directory.path())
        .unwrap()
        .commit_failed_partial_ready_marker(
            &["json".to_owned()],
            "distributed run lost 1 of 2 worker group(s)",
        )
        .unwrap();
    assert_eq!(
        std::fs::read(&marker).unwrap(),
        br#"{"ready":true,"was_cancelled":false,"partial":true,"terminal_phase":"Failed","terminal_error":"distributed run lost 1 of 2 worker group(s)","failed_exporters":["json"]}"#
    );
}

#[test]
fn material_loss_is_partial_even_when_every_exporter_succeeded() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    let marker = root
        .commit_failed_partial_ready_marker(&[], "lost worker group 1")
        .unwrap();
    let payload: serde_json::Value =
        serde_json::from_slice(&std::fs::read(marker).unwrap()).unwrap();
    assert_eq!(payload["partial"], true);
    assert_eq!(payload["terminal_phase"], "Failed");
    assert_eq!(payload["terminal_error"], "lost worker group 1");
    assert!(payload.get("failed_exporters").is_none());
}

#[test]
fn failed_partial_readiness_requires_a_material_loss_reason() {
    let _guard = lock();
    let directory = temporary_directory();
    let root = PreparedResultsRoot::prepare(directory.path()).unwrap();
    assert!(root.commit_failed_partial_ready_marker(&[], " \n").is_err());
    assert!(!directory.path().join(READY_MARKER_NAME).exists());
}
