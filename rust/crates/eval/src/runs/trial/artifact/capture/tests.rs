// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Durable custody proofs retain original declarations, raw names and verified FDs.

use super::*;
use crate::runs::trial::artifact::tree::tests::artifact;
use std::{
    fs,
    os::unix::{
        ffi::OsStrExt,
        fs::{PermissionsExt, symlink},
    },
};

fn payload(artifact: &CollectedArtifact) -> &ArtifactPayload {
    let ArtifactOutcome::Collected { payload } = &artifact.outcome else {
        panic!("collected artifact");
    };
    payload
}
fn bytes(payload: &ArtifactPayload, ordinal: usize) -> Vec<u8> {
    let mut bytes = Vec::new();
    payload
        .member_reader(ordinal)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    bytes
}
fn collection() -> Vec<CollectedArtifact> {
    let tree = artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"binary-\xff", b'0', 0o640, b"\0\xff\x80binary"),
            (b"link", b'2', 0o777, b"./binary-\xff"),
            (b"hard", b'1', 0o640, b"binary-\xff"),
        ],
        true,
        true,
        "different-destination",
    );
    let declaration = tree.declaration.clone();
    let mut selected = artifact(
        &[(b"selected", b'2', 0o777, b"/missing-\xff")],
        false,
        false,
        "selected",
    );
    selected.declaration =
        ArtifactSpec::exact_file_for_service("/selected".into(), ComposeServiceName::main());
    vec![
        tree,
        CollectedArtifact {
            declaration: declaration.clone(),
            collection_kind: Some(crate::runs::trial::ArtifactKind::Directory),
            outcome: ArtifactOutcome::Unavailable,
        },
        CollectedArtifact {
            declaration: declaration.clone(),
            collection_kind: Some(crate::runs::trial::ArtifactKind::Directory),
            outcome: ArtifactOutcome::Refused,
        },
        CollectedArtifact {
            declaration: declaration.clone(),
            collection_kind: Some(crate::runs::trial::ArtifactKind::Directory),
            outcome: ArtifactOutcome::Collision,
        },
        selected,
        CollectedArtifact {
            declaration: declaration.clone(),
            collection_kind: Some(crate::runs::trial::ArtifactKind::File),
            outcome: ArtifactOutcome::Missing,
        },
        CollectedArtifact {
            declaration,
            collection_kind: None,
            outcome: ArtifactOutcome::Unsupported,
        },
    ]
}

#[test]
fn declaration_correspondence_preserves_order_and_unknown_original_provenance() {
    let declaration =
        ArtifactSpec::exact_file_for_service("/original".into(), ComposeServiceName::main());
    let mut captured = vec![CollectedArtifact {
        declaration: declaration.clone(),
        collection_kind: Some(crate::runs::trial::ArtifactKind::File),
        outcome: ArtifactOutcome::Missing,
    }];
    assert!(
        !validate_captured_declarations(&captured, std::slice::from_ref(&declaration)).unwrap()
    );
    assert!(validate_captured_declarations(&captured, &[]).is_err());
    let foreign =
        ArtifactSpec::exact_file_for_service("/foreign".into(), ComposeServiceName::main());
    assert!(validate_captured_declarations(&captured, std::slice::from_ref(&foreign)).is_err());
    let unknown = declaration.clone().with_service_presence(None).unwrap();
    assert!(validate_captured_declarations(&captured, std::slice::from_ref(&unknown)).is_err());
    captured[0].declaration = unknown;
    assert!(validate_captured_declarations(&captured, std::slice::from_ref(&declaration)).unwrap());
    captured[0].declaration = declaration.clone();
    captured[0].collection_kind = None;
    assert!(validate_captured_declarations(&captured, std::slice::from_ref(&declaration)).unwrap());
    captured.push(CollectedArtifact {
        declaration: foreign.clone(),
        collection_kind: Some(crate::runs::trial::ArtifactKind::File),
        outcome: ArtifactOutcome::Missing,
    });
    assert!(
        validate_captured_declarations(&captured, &[declaration.clone(), foreign.clone()]).is_ok()
    );
    assert!(validate_captured_declarations(&captured, &[foreign, declaration]).is_err());
}

#[test]
fn original_timestamp_fields_survive_sealed_reload_and_absence_stays_absent() {
    use crate::runs::trial::{artifact::payload::ArtifactMtime, artifact::spool::ArtifactSpool};
    let raw_time = b"  +1700000000.123456789  ";
    for without_mtime in [false, true] {
        let trial = tempfile::tempdir().unwrap();
        let mut capture = artifact(&[(b"file", b'0', 0o640, b"original")], false, false, "data");
        let ArtifactOutcome::Collected { payload: owner } = &mut capture.outcome else {
            unreachable!()
        };
        let captured_payload = std::sync::Arc::get_mut(owner).unwrap();
        if without_mtime {
            captured_payload.archive.members[0].mtime = None;
        } else {
            let ArtifactSpool::Temporary(names) = &mut captured_payload.archive.names else {
                unreachable!()
            };
            let offset = names.seek(SeekFrom::End(0)).unwrap();
            names.write_all(raw_time).unwrap();
            captured_payload.archive.members[0].mtime = Some(ArtifactMtime::Pax {
                offset,
                length: raw_time.len() as u64,
            });
        }
        let expected = captured_payload.member(0).unwrap().mtime;
        let seal = persist_raw_artifacts(trial.path(), &[capture]).unwrap();
        let descriptor = trial
            .path()
            .join("verification-input/artifacts/descriptor.json");
        let before = fs::read(&descriptor).unwrap();
        let restored = reload_raw_artifacts(trial.path(), &seal).unwrap();
        let payload = payload(&restored[0]);
        assert_eq!(payload.member(0).unwrap().mtime, expected);
        assert_eq!(bytes(payload, 0), b"original");
        if without_mtime {
            assert!(payload.mtime_reader(0).unwrap().is_none());
            let document: serde_json::Value = serde_json::from_slice(&before).unwrap();
            assert!(
                document["artifacts"][0]["capture"]["members"][0]
                    .get("mtime")
                    .is_none()
            );
        } else {
            let mut actual = Vec::new();
            payload
                .mtime_reader(0)
                .unwrap()
                .unwrap()
                .read_to_end(&mut actual)
                .unwrap();
            assert_eq!(actual, raw_time);
        }
        assert_eq!(fs::read(descriptor).unwrap(), before);
    }
    let trial = tempfile::tempdir().unwrap();
    let mut capture = artifact(&[(b"file", b'0', 0o640, b"original")], false, false, "data");
    let ArtifactOutcome::Collected { payload } = &mut capture.outcome else {
        unreachable!()
    };
    std::sync::Arc::get_mut(payload).unwrap().archive.members[0].mtime = Some(ArtifactMtime::Pax {
        offset: u64::MAX,
        length: 1,
    });
    assert!(persist_raw_artifacts(trial.path(), &[capture]).is_err());
    assert!(!trial.path().join("verification-input/artifacts").exists());
}

#[test]
fn failed_collection_kind_survives_sealed_reload_without_suffix_guessing() {
    let declaration = ArtifactSpec::collected("/folder.txt".into(), None, vec!["cache".into()]);
    for kind in [Some(crate::runs::trial::ArtifactKind::Directory), None] {
        let trial = tempfile::tempdir().unwrap();
        let capture = CollectedArtifact {
            declaration: declaration.clone(),
            collection_kind: kind,
            outcome: ArtifactOutcome::Unavailable,
        };
        let seal = persist_raw_artifacts(trial.path(), &[capture]).unwrap();
        let restored = reload_raw_artifacts(trial.path(), &seal).unwrap();
        assert_eq!(restored[0].collection_kind, kind);
        let manifest = crate::runs::trial::artifact::manifest::Entry::captured(&restored[0]);
        if kind.is_some() {
            let value = manifest.unwrap().control_value().unwrap();
            assert_eq!(value["type"], "directory");
            assert_eq!(value["exclude"], serde_json::json!(["cache"]));
        } else {
            assert!(manifest.is_err());
            assert_eq!(
                crate::runs::trial::artifact::projection::prepare_verifier_artifacts(&restored)
                    .unwrap()
                    .issues,
                [crate::runs::trial::ArtifactTransferIssue::Unavailable {
                    ordinal: 0,
                    cause: crate::runs::trial::ArtifactTransferCause::CollectionKindProvenanceUnavailable
                }]
            );
        }
    }
    let trial = tempfile::tempdir().unwrap();
    let mut capture = artifact(&[(b"file", b'0', 0o640, b"bytes")], false, false, "data");
    capture.collection_kind = Some(crate::runs::trial::ArtifactKind::Directory);
    assert!(persist_raw_artifacts(trial.path(), &[capture]).is_err());
    assert!(!trial.path().join("verification-input/artifacts").exists());
}

#[test]
fn missing_service_presence_remains_unknown_without_rewriting_the_original_seal() {
    let value = serde_json::json!({
        "source": "/data", "destination": null, "exclude": [],
        "service": "main", "exact_file": false,
    });
    let declaration: Declaration = serde_json::from_value(value.clone()).unwrap();
    let declaration = declaration.admitted().unwrap();
    assert_eq!(declaration.service_presence(), None);
    assert_eq!(
        serde_json::to_value(Declaration::stored(&declaration)).unwrap(),
        value
    );
    let trial = tempfile::tempdir().unwrap();
    let mut capture = artifact(&[(b"file", b'0', 0o640, b"original")], false, false, "data");
    capture.declaration = declaration;
    let seal = persist_raw_artifacts(trial.path(), &[capture]).unwrap();
    let descriptor = trial
        .path()
        .join("verification-input/artifacts/descriptor.json");
    let original = fs::read(&descriptor).unwrap();
    let restored = reload_raw_artifacts(trial.path(), &seal).unwrap();
    assert_eq!(restored[0].declaration.service_presence(), None);
    assert_eq!(bytes(payload(&restored[0]), 0), b"original");
    assert_eq!(fs::read(&descriptor).unwrap(), original);
    assert!(reload_raw_artifacts(trial.path(), &seal).is_ok());
    let explicit = ArtifactSpec::collected_for_service(
        "/data".into(),
        None,
        vec![],
        ComposeServiceName::main(),
    );
    let implicit = ArtifactSpec::collected("/data".into(), None, vec![]);
    for (declaration, expected) in [(explicit, true), (implicit, false)] {
        let decoded = Declaration::stored(&declaration).admitted().unwrap();
        assert_eq!(decoded.service_presence(), Some(expected));
    }
}

#[test]
fn durable_roundtrip_preserves_order_outcomes_spans_raw_bytes_and_capture_identity() {
    let trial = tempfile::tempdir().unwrap();
    let original = collection();
    let seal = persist_raw_artifacts(trial.path(), &original).unwrap();
    assert_eq!(seal.artifact_count(), 7);
    assert_eq!(seal.member_count(), 5);
    let encoded = serde_json::to_vec(&seal).unwrap();
    assert!(!String::from_utf8_lossy(&encoded).contains(trial.path().to_str().unwrap()));
    let expected: ArtifactCaptureSeal = serde_json::from_slice(&encoded).unwrap();
    let restored = reload_raw_artifacts(trial.path(), &expected).unwrap();
    assert!(matches!(restored[1].outcome, ArtifactOutcome::Unavailable));
    assert!(matches!(restored[2].outcome, ArtifactOutcome::Refused));
    assert!(matches!(restored[3].outcome, ArtifactOutcome::Collision));
    assert!(restored[4].declaration.is_exact_file());
    assert!(matches!(restored[5].outcome, ArtifactOutcome::Missing));
    assert!(matches!(restored[6].outcome, ArtifactOutcome::Unsupported));
    for (before, after) in original.iter().zip(&restored) {
        assert_eq!(before.declaration, after.declaration);
        assert_eq!(before.outcome.label(), after.outcome.label());
        if let ArtifactOutcome::Collected { payload: before } = &before.outcome {
            let after = payload(after);
            assert_eq!(before.capture_identity(), after.capture_identity());
            assert_eq!(before.is_directory(), after.is_directory());
            assert_eq!(before.len(), after.len());
            for ordinal in 0..before.len() {
                let left = before.member(ordinal).unwrap();
                let right = after.member(ordinal).unwrap();
                assert_eq!(left.mtime, right.mtime);
                assert_eq!(
                    (left.kind, left.mode, left.offset, left.length, left.sha256),
                    (
                        right.kind,
                        right.mode,
                        right.offset,
                        right.length,
                        right.sha256
                    )
                );
                assert_eq!(
                    before.raw_path(ordinal).unwrap(),
                    after.raw_path(ordinal).unwrap()
                );
                assert_eq!(
                    before.path(ordinal).unwrap().as_os_str().as_bytes(),
                    after.path(ordinal).unwrap().as_os_str().as_bytes()
                );
                assert_eq!(
                    before.link_target(ordinal).unwrap(),
                    after.link_target(ordinal).unwrap()
                );
                assert_eq!(
                    before.hardlink_target(ordinal).unwrap(),
                    after.hardlink_target(ordinal).unwrap()
                );
                assert_eq!(bytes(before, ordinal), bytes(after, ordinal));
            }
        }
    }
    drop(original);
    drop(restored);
    for _ in 0..3 {
        let restarted = reload_raw_artifacts(trial.path(), &expected).unwrap();
        assert_eq!(bytes(payload(&restarted[0]), 1), b"\0\xff\x80binary");
    }
    let error = persist_raw_artifacts(trial.path(), &[]).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
}

#[test]
fn missing_modified_truncated_and_symlinked_leaves_never_become_empty_success() {
    for leaf in [DESCRIPTOR, PAYLOADS, NAMES] {
        for damage in ["missing", "truncate", "modify", "symlink", "public"] {
            let trial = tempfile::tempdir().unwrap();
            let seal = persist_raw_artifacts(trial.path(), &collection()).unwrap();
            let path = trial.path().join("verification-input/artifacts").join(leaf);
            match damage {
                "missing" => fs::remove_file(&path).unwrap(),
                "truncate" => fs::OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .unwrap()
                    .set_len(0)
                    .unwrap(),
                "modify" => {
                    let mut file = fs::OpenOptions::new().write(true).open(&path).unwrap();
                    file.write_all(b"!").unwrap();
                }
                "symlink" => {
                    fs::remove_file(&path).unwrap();
                    symlink("/dev/null", &path).unwrap();
                }
                "public" => fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap(),
                _ => unreachable!(),
            }
            assert!(
                reload_raw_artifacts(trial.path(), &seal).is_err(),
                "{leaf}: {damage}"
            );
        }
    }
    let trial = tempfile::tempdir().unwrap();
    let seal = persist_raw_artifacts(trial.path(), &[]).unwrap();
    assert!(
        reload_raw_artifacts(trial.path(), &seal)
            .unwrap()
            .is_empty()
    );
    fs::remove_dir_all(trial.path().join("verification-input/artifacts")).unwrap();
    assert!(reload_raw_artifacts(trial.path(), &seal).is_err());
}

#[test]
fn expected_seal_is_strict_and_does_not_adopt_a_replacement_capture() {
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    let seal = persist_raw_artifacts(first.path(), &collection()).unwrap();
    let other = persist_raw_artifacts(
        second.path(),
        &[artifact(
            &[(b"other", b'0', 0o600, b"other")],
            false,
            false,
            "other",
        )],
    )
    .unwrap();
    assert_ne!(seal, other);
    assert!(reload_raw_artifacts(second.path(), &seal).is_err());
    let mut json = serde_json::to_value(&seal).unwrap();
    json["host_path"] = serde_json::json!("/tmp/injected");
    assert!(serde_json::from_value::<ArtifactCaptureSeal>(json).is_err());
    let mut wrong = seal.clone();
    wrong.members += 1;
    assert!(reload_raw_artifacts(first.path(), &wrong).is_err());
    let mut wrong = seal;
    wrong.version += 1;
    assert!(reload_raw_artifacts(first.path(), &wrong).is_err());
}

#[test]
fn readers_keep_verified_inode_custody_after_path_replacement() {
    let trial = tempfile::tempdir().unwrap();
    let seal = persist_raw_artifacts(trial.path(), &collection()).unwrap();
    let retained = reload_raw_artifacts(trial.path(), &seal).unwrap();
    let root = trial.path().join("verification-input/artifacts");
    for leaf in [PAYLOADS, NAMES] {
        let path = root.join(leaf);
        fs::remove_file(&path).unwrap();
        symlink("/dev/null", &path).unwrap();
    }
    assert_eq!(bytes(payload(&retained[0]), 1), b"\0\xff\x80binary");
    assert_eq!(payload(&retained[0]).raw_path(1).unwrap(), b"binary-\xff");
    assert_eq!(
        payload(&retained[0]).link_target(2).unwrap().unwrap(),
        b"./binary-\xff"
    );
    assert!(reload_raw_artifacts(trial.path(), &seal).is_err());
}

#[test]
fn failed_persistence_publishes_no_capture_and_can_be_retried() {
    let trial = tempfile::tempdir().unwrap();
    let mut bad = artifact(&[(b"file", b'0', 0o600, b"content")], false, false, "file");
    let ArtifactOutcome::Collected { payload } = &mut bad.outcome else {
        unreachable!();
    };
    std::sync::Arc::get_mut(payload).unwrap().archive.members[0].sha256 = [0; 32];
    assert!(persist_raw_artifacts(trial.path(), &[bad]).is_err());
    assert!(!trial.path().join("verification-input/artifacts").exists());
    assert_eq!(
        fs::read_dir(trial.path().join("verification-input"))
            .unwrap()
            .count(),
        0
    );
    persist_raw_artifacts(trial.path(), &collection()).unwrap();
}

#[test]
fn untrusted_parent_symlinks_cannot_redirect_capture_reads_or_writes() {
    let trial = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    fs::write(outside.path().join("canary"), b"unchanged").unwrap();
    symlink(outside.path(), trial.path().join("verification-input")).unwrap();
    assert!(persist_raw_artifacts(trial.path(), &collection()).is_err());
    assert_eq!(
        fs::read(outside.path().join("canary")).unwrap(),
        b"unchanged"
    );
    assert_eq!(fs::read_dir(outside.path()).unwrap().count(), 1);
}

#[test]
fn held_directory_roundtrip_survives_path_replacement() {
    let trial = tempfile::tempdir().unwrap();
    let directory = aiperf_core::fsio::artifact_file::open_run_directory(trial.path()).unwrap();
    let relocation = tempfile::tempdir().unwrap();
    let held = relocation.path().join("original-trial");
    fs::rename(trial.path(), &held).unwrap();
    fs::create_dir(trial.path()).unwrap();
    let original = collection();
    let seal = persist_raw_artifacts_at(&directory, &original).unwrap();
    assert_eq!(seal.artifact_count(), 7);
    assert_eq!(seal.member_count(), 5);
    let encoded = serde_json::to_vec(&seal).unwrap();
    assert!(!String::from_utf8_lossy(&encoded).contains(trial.path().to_str().unwrap()));
    let expected: ArtifactCaptureSeal = serde_json::from_slice(&encoded).unwrap();
    let restored = reload_raw_artifacts_at(&directory, &expected).unwrap();
    assert!(matches!(restored[1].outcome, ArtifactOutcome::Unavailable));
    assert!(matches!(restored[2].outcome, ArtifactOutcome::Refused));
    assert!(matches!(restored[3].outcome, ArtifactOutcome::Collision));
    assert!(restored[4].declaration.is_exact_file());
    assert!(matches!(restored[5].outcome, ArtifactOutcome::Missing));
    assert!(matches!(restored[6].outcome, ArtifactOutcome::Unsupported));
    for (before, after) in original.iter().zip(&restored) {
        assert_eq!(before.declaration, after.declaration);
        assert_eq!(before.outcome.label(), after.outcome.label());
        if let ArtifactOutcome::Collected { payload: before } = &before.outcome {
            let after = payload(after);
            assert_eq!(before.capture_identity(), after.capture_identity());
            assert_eq!(before.is_directory(), after.is_directory());
            assert_eq!(before.len(), after.len());
            for ordinal in 0..before.len() {
                let left = before.member(ordinal).unwrap();
                let right = after.member(ordinal).unwrap();
                assert_eq!(left.mtime, right.mtime);
                assert_eq!(
                    (left.kind, left.mode, left.offset, left.length, left.sha256),
                    (
                        right.kind,
                        right.mode,
                        right.offset,
                        right.length,
                        right.sha256
                    )
                );
                assert_eq!(
                    before.raw_path(ordinal).unwrap(),
                    after.raw_path(ordinal).unwrap()
                );
                assert_eq!(
                    before.path(ordinal).unwrap().as_os_str().as_bytes(),
                    after.path(ordinal).unwrap().as_os_str().as_bytes()
                );
                assert_eq!(
                    before.link_target(ordinal).unwrap(),
                    after.link_target(ordinal).unwrap()
                );
                assert_eq!(
                    before.hardlink_target(ordinal).unwrap(),
                    after.hardlink_target(ordinal).unwrap()
                );
                assert_eq!(bytes(before, ordinal), bytes(after, ordinal));
            }
        }
    }
    drop(original);
    drop(restored);
    for _ in 0..3 {
        let restarted = reload_raw_artifacts_at(&directory, &expected).unwrap();
        assert_eq!(bytes(payload(&restarted[0]), 1), b"\0\xff\x80binary");
    }
    let error = persist_raw_artifacts_at(&directory, &[]).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
    assert!(
        held.join("verification-input/artifacts/descriptor.json")
            .is_file()
    );
    assert!(!trial.path().join("verification-input").exists());
}
