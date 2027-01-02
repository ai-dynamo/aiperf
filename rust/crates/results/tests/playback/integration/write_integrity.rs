// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! Generic `write_bundle` publication integrity: create-new refusal preserves
//! existing data, and Unix no-follow custody refuses symlink targets. Controls
//! cover absent and simulated truncated manifests; a sync error can instead
//! leave a complete readable bundle whose durability was not established.

use aiperf_results::playback::{BundleContent, read_bundle, write_bundle};

fn minimal_content<'a>(
    events: &'a [aiperf_results::playback::PlaybackEventV1],
) -> BundleContent<'a> {
    BundleContent {
        bundle_id: "bundle",
        execution_id: "attempt",
        source_definition_digest: "0000000000000000000000000000000000000000000000000000000000000001",
        source_kind: "recorded_agent_replay",
        result_state: "succeeded",
        integrity_state: "verified",
        comparability: true,
        redaction_policy: "aiperf.playback.v1",
        events,
        artifacts: &[],
    }
}

fn started_and_terminal() -> Vec<aiperf_results::playback::PlaybackEventV1> {
    use aiperf_results::playback::{EventDetail, PlaybackEventV1, PlaybackOutcomeAxes};
    vec![
        PlaybackEventV1 {
            event_id: "ev-0".to_owned(),
            sequence: 0,
            offset_ns: 0,
            parent_event_ids: vec![],
            detail: EventDetail::ExecutionStarted {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "running".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
            },
        },
        PlaybackEventV1 {
            event_id: "ev-1".to_owned(),
            sequence: 1,
            offset_ns: 10,
            parent_event_ids: vec!["ev-0".to_owned()],
            detail: EventDetail::ExecutionTerminal {
                source_kind: "recorded_agent_replay".to_owned(),
                axes: PlaybackOutcomeAxes {
                    result_state: "succeeded".to_owned(),
                    integrity_state: "verified".to_owned(),
                    comparability: true,
                },
                terminal_reason: "completed".to_owned(),
            },
        },
    ]
}

#[test]
fn existing_file_is_never_truncated() {
    let dir = tempfile::tempdir().unwrap();
    let ledger = dir.path().join("ledger.jsonl");
    std::fs::write(&ledger, b"pre-existing evidence").unwrap();
    let events = started_and_terminal();
    let result = write_bundle(dir.path(), &minimal_content(&events));
    assert!(matches!(
        result,
        Err(aiperf_results::playback::write::WriteError::Io(ref error))
            if error.kind() == std::io::ErrorKind::AlreadyExists
    ));
    assert_eq!(std::fs::read(&ledger).unwrap(), b"pre-existing evidence");
    assert!(!dir.path().join("manifest.json").exists());
}

#[test]
fn pre_existing_empty_directory_is_reused() {
    let dir = tempfile::tempdir().unwrap();
    let bundle = dir.path().join("bundle");
    std::fs::create_dir(&bundle).unwrap();
    let events = started_and_terminal();
    write_bundle(&bundle, &minimal_content(&events)).unwrap();
    read_bundle(&bundle).unwrap();
}

#[test]
fn failure_after_earlier_files_leaves_manifest_less_partial_and_preserves_existing_entry() {
    let dir = tempfile::tempdir().unwrap();
    // Deterministic partial-publication control: manifest creation fails after
    // the ledger and artifact index have been written and synced.
    std::fs::create_dir(dir.path().join("manifest.json")).unwrap();
    let events = started_and_terminal();
    let result = write_bundle(dir.path(), &minimal_content(&events));
    assert!(matches!(
        result,
        Err(aiperf_results::playback::write::WriteError::Io(_))
    ));
    // No rollback is claimed: earlier files remain on disk.
    assert!(dir.path().join("ledger.jsonl").is_file());
    assert!(dir.path().join("artifacts.json").is_file());
    // The pre-existing entry was not replaced.
    assert!(dir.path().join("manifest.json").is_dir());
    // Readers refuse the incomplete publication.
    assert!(read_bundle(dir.path()).is_err());
}

#[test]
fn truncated_manifest_is_rejected_and_prior_files_preserved() {
    // Simulated mid-manifest interruption (same direct-patch convention as the
    // decoder rejection matrix): ledger and artifact index complete, manifest
    // partial. Readers must reject the directory; the partial publication
    // stays in place — no rollback is claimed.
    let complete = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(complete.path(), &minimal_content(&events)).unwrap();

    let dir = tempfile::tempdir().unwrap();
    std::fs::copy(
        complete.path().join("ledger.jsonl"),
        dir.path().join("ledger.jsonl"),
    )
    .unwrap();
    std::fs::copy(
        complete.path().join("artifacts.json"),
        dir.path().join("artifacts.json"),
    )
    .unwrap();
    let manifest = std::fs::read(complete.path().join("manifest.json")).unwrap();
    std::fs::write(
        dir.path().join("manifest.json"),
        &manifest[..manifest.len() / 2],
    )
    .unwrap();

    assert!(read_bundle(dir.path()).is_err());
    assert_eq!(
        std::fs::read(dir.path().join("ledger.jsonl")).unwrap(),
        std::fs::read(complete.path().join("ledger.jsonl")).unwrap()
    );
}

#[cfg(unix)]
#[test]
fn symlinked_file_name_is_refused_and_target_untouched() {
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    let target = outside.path().join("canary");
    std::fs::write(&target, b"host data").unwrap();
    std::os::unix::fs::symlink(&target, dir.path().join("ledger.jsonl")).unwrap();
    let events = started_and_terminal();
    assert!(write_bundle(dir.path(), &minimal_content(&events)).is_err());
    assert_eq!(std::fs::read(&target).unwrap(), b"host data");
    assert!(
        dir.path()
            .join("ledger.jsonl")
            .symlink_metadata()
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(!dir.path().join("manifest.json").exists());
}

#[cfg(unix)]
#[test]
fn symlinked_bundle_root_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let real = tempfile::tempdir().unwrap();
    let link = dir.path().join("bundle");
    std::os::unix::fs::symlink(real.path(), &link).unwrap();
    let events = started_and_terminal();
    assert!(write_bundle(&link, &minimal_content(&events)).is_err());
    assert_eq!(std::fs::read_dir(real.path()).unwrap().count(), 0);
}

#[cfg(unix)]
#[test]
fn trailing_separator_symlinked_root_is_refused() {
    // A trailing separator forces the kernel to resolve a symlink leaf before
    // `O_NOFOLLOW` applies; the leaf open strips trailing separators so the
    // refusal still holds and nothing is published into the link target.
    let dir = tempfile::tempdir().unwrap();
    let real = tempfile::tempdir().unwrap();
    let link = dir.path().join("bundle");
    std::os::unix::fs::symlink(real.path(), &link).unwrap();
    let mut root = link.into_os_string();
    root.push("/");
    let root = std::path::PathBuf::from(root);
    let events = started_and_terminal();
    assert!(write_bundle(&root, &minimal_content(&events)).is_err());
    assert_eq!(std::fs::read_dir(real.path()).unwrap().count(), 0);
}

#[cfg(unix)]
#[test]
fn written_files_are_owner_only() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let events = started_and_terminal();
    write_bundle(dir.path(), &minimal_content(&events)).unwrap();
    for name in ["ledger.jsonl", "artifacts.json", "manifest.json"] {
        let mode = std::fs::metadata(dir.path().join(name))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "{name} must be owner-only");
    }
}

/// Assert `write_bundle` refuses `content` with the reader's own refusal and
/// publishes nothing.
fn assert_writer_refuses(
    label: &str,
    content: &BundleContent<'_>,
    expected: impl Fn(&aiperf_results::playback::decode::DecodeError) -> bool,
) {
    let dir = tempfile::tempdir().unwrap();
    let error = write_bundle(dir.path(), content)
        .expect_err("the writer must refuse a bundle its own reader refuses");
    match &error {
        aiperf_results::playback::write::WriteError::InvalidBundle(decode) => {
            assert!(
                expected(decode),
                "{label}: unexpected reader refusal {decode:?}"
            );
        }
        other => panic!("{label}: expected InvalidBundle, got {other:?}"),
    }
    for name in ["ledger.jsonl", "artifacts.json", "manifest.json"] {
        assert!(
            !dir.path().join(name).exists(),
            "{label}: {name} must not be published"
        );
    }
}

/// The writer-side rule: a bundle `read_bundle` would refuse must never be
/// published: `encode_bundle` validates the seven manifest identities, ledger
/// ordering/terminal and artifact sort order, so `write_bundle` never returns
/// `Ok(())` for a directory a reader would reject.
#[test]
fn writer_refuses_every_bundle_its_reader_refuses() {
    use aiperf_results::playback::decode::DecodeError;
    use aiperf_results::playback::{ArtifactDescriptor, BundleContent};

    let valid_events = started_and_terminal();

    // A blank manifest identity: `validate_identity` refuses it.
    let mut blank_bundle_id = minimal_content(&valid_events);
    blank_bundle_id.bundle_id = "   ";
    assert_writer_refuses("blank bundle_id", &blank_bundle_id, |error| {
        matches!(error, DecodeError::InvalidManifest(_))
    });

    // `source_definition_digest` is not a 64-character lowercase hex digest.
    let mut bad_digest = minimal_content(&valid_events);
    bad_digest.source_definition_digest = "not-a-blake3-digest";
    assert_writer_refuses(
        "non-digest source_definition_digest",
        &bad_digest,
        |error| matches!(error, DecodeError::InvalidManifest(_)),
    );

    // Artifact descriptors must be sorted by digest; the reader refuses an
    // unsorted index.
    let unsorted_artifacts = [
        ArtifactDescriptor {
            digest: "0000000000000000000000000000000000000000000000000000000000000002".to_owned(),
            length: 1,
            role: "b".to_owned(),
        },
        ArtifactDescriptor {
            digest: "0000000000000000000000000000000000000000000000000000000000000001".to_owned(),
            length: 1,
            role: "a".to_owned(),
        },
    ];
    let unsorted = BundleContent {
        artifacts: &unsorted_artifacts,
        ..minimal_content(&valid_events)
    };
    assert_writer_refuses("unsorted artifacts", &unsorted, |error| {
        matches!(error, DecodeError::InvalidArtifacts(_))
    });

    // A noncontiguous sequence: the reader refuses the row.
    let mut noncontiguous_events = valid_events.clone();
    noncontiguous_events[1].sequence = 5;
    let noncontiguous = minimal_content(&noncontiguous_events);
    assert_writer_refuses("noncontiguous sequence", &noncontiguous, |error| {
        matches!(error, DecodeError::InvalidRow(_, _))
    });

    // A ledger with no terminal event: the reader refuses the ledger.
    let no_terminal_events = vec![valid_events[0].clone()];
    let no_terminal = minimal_content(&no_terminal_events);
    assert_writer_refuses("missing terminal event", &no_terminal, |error| {
        matches!(error, DecodeError::InvalidLedger(_))
    });
}
