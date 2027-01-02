// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Raw-admission-to-owned-inode DATA timestamp and source-derived COPY mode proof.

use super::*;
use crate::model::wire::plan::ArtifactSpec;
use crate::runs::trial::artifact::payload::mtime::{TimestampError, is_conversion_failure};
use serde_json::Value;
use std::sync::Arc;

fn captured(case: &Value) -> CollectedArtifact {
    let mut raw = tempfile::NamedTempFile::new().unwrap();
    {
        let mut builder = tar::Builder::new(raw.as_file_mut());
        for member in case["recipe"].as_array().unwrap() {
            let mut header = tar::Header::new_gnu();
            let kind = member["kind"].as_str().unwrap();
            header.set_path(member["path"].as_str().unwrap()).unwrap();
            header.set_mode(if kind == "directory" { 0o755 } else { 0o640 });
            header.set_mtime(0);
            let body = member["body"].as_str().unwrap().as_bytes();
            header.set_entry_type(match kind {
                "directory" => tar::EntryType::dir(),
                "file" => tar::EntryType::file(),
                "symlink" => tar::EntryType::symlink(),
                "hardlink" => tar::EntryType::hard_link(),
                _ => panic!("unexpected test case"),
            });
            let data = if kind == "file" { body } else { b"" };
            if matches!(kind, "symlink" | "hardlink") {
                header.set_link_name_literal(body).unwrap();
            }
            header.set_size(data.len() as u64);
            header.set_cksum();
            builder
                .append_pax_extensions([(
                    "mtime",
                    member["pax_mtime"].as_str().unwrap().as_bytes(),
                )])
                .unwrap();
            builder
                .append_data(&mut header, member["path"].as_str().unwrap(), data)
                .unwrap();
        }
        builder.finish().unwrap();
    }
    let bytes = std::fs::read(raw.path()).unwrap();
    let archive = crate::runs::trial::archive_normalize::normalize(
        raw.as_file(),
        Sha256::digest(&bytes).into(),
        bytes.len() as u64,
        &mut || Ok(()),
    )
    .unwrap();
    CollectedArtifact {
        declaration: ArtifactSpec::collected(
            "/data".into(),
            Some("data".into()),
            vec!["never-match".into()],
        ),
        collection_kind: Some(crate::runs::trial::ArtifactKind::Directory),
        outcome: ArtifactOutcome::Collected {
            payload: Arc::new(ArtifactPayload {
                archive,
                is_directory: true,
            }),
        },
    }
}

#[test]
fn data_application_matches_actual_python_timestamp_and_prefix_effects() {
    let fixture: Value = serde_json::from_slice(include_bytes!(
        "../../../../../../../tests/runs/fixtures/artifact_data_timestamp_effects_python313.json"
    ))
    .unwrap();
    assert_eq!(fixture["python"], "3.13.12");
    for case in fixture["cases"].as_array().unwrap() {
        let artifact = captured(case);
        let directory = tempfile::tempdir().unwrap();
        let seal =
            crate::runs::trial::persist_raw_artifacts(directory.path(), &[artifact]).unwrap();
        let artifact = crate::runs::trial::reload_raw_artifacts(directory.path(), &seal)
            .unwrap()
            .remove(0);
        let mut tree = Tree::create(directory.path(), TreeKind::Declared).unwrap();
        let result = tree.materialize(&artifact, Path::new("data"));
        if let Some(expected) = case["error"].as_str() {
            let error = result.unwrap_err();
            assert!(is_conversion_failure(&error), "{}: {error}", case["name"]);
            let actual = error
                .get_ref()
                .unwrap()
                .downcast_ref::<TimestampError>()
                .unwrap();
            assert!(matches!(
                (expected, actual),
                ("ValueError", TimestampError::NotANumber)
                    | ("OverflowError", TimestampError::Overflow)
            ));
        } else {
            result.unwrap();
        }
        for observed in case["observed"].as_array().unwrap() {
            let path = directory
                .path()
                .join("artifacts/data")
                .join(observed["path"].as_str().unwrap());
            let metadata = std::fs::symlink_metadata(&path).unwrap();
            let alias = directory
                .path()
                .join("artifacts/data")
                .join(observed["same_inode_as"].as_str().unwrap());
            let alias = std::fs::symlink_metadata(alias).unwrap();
            assert_eq!(
                (metadata.dev(), metadata.ino()),
                (alias.dev(), alias.ino()),
                "{case}"
            );
            if let Some(target) = observed["target"].as_str() {
                assert!(metadata.is_symlink());
                assert_eq!(std::fs::read_link(path).unwrap(), Path::new(target));
            } else if let Some(contents) = observed["contents"].as_str() {
                assert!(metadata.is_file());
                assert_eq!(std::fs::read(&path).unwrap(), contents.as_bytes());
            }
            if let Some(expected) = observed["mtime_ns"].as_i64() {
                assert_eq!(
                    i128::from(metadata.mtime()) * 1_000_000_000
                        + i128::from(metadata.mtime_nsec()),
                    i128::from(expected),
                    "{case}"
                );
            }
        }
        let expected: std::collections::BTreeSet<_> = case["observed"]
            .as_array()
            .unwrap()
            .iter()
            .map(|entry| entry["path"].as_str().unwrap())
            .collect();
        for entry in case["recipe"].as_array().unwrap() {
            let relative = entry["path"].as_str().unwrap();
            if !expected.contains(relative) {
                assert!(
                    std::fs::symlink_metadata(
                        directory.path().join("artifacts/data").join(relative)
                    )
                    .is_err(),
                    "{case}"
                );
            }
        }
        let projected =
            crate::runs::trial::artifact::projection::prepare_verifier_artifacts(&[artifact])
                .unwrap();
        assert_eq!(
            projected.applications[0],
            if case["error"].is_null() {
                crate::runs::trial::artifact::projection::HostApplication::Applied
            } else {
                crate::runs::trial::artifact::projection::HostApplication::FailedPrefix
            }
        );
    }
}

#[test]
fn copy_hardlink_chmod_changes_regular_aliases_without_following_symlink_targets() {
    let artifact = crate::runs::trial::artifact::tree::tests::artifact(
        &[
            (b".", b'5', 0o755, b""),
            (b"file", b'0', 0o640, b"A"),
            (b"alias", b'1', 0o751, b"file"),
            (b"sym", b'2', 0o777, b"file"),
            (b"sym-alias", b'1', 0o600, b"sym"),
        ],
        true,
        false,
        "data",
    );
    let directory = tempfile::tempdir().unwrap();
    let mut tree = Tree::create(directory.path(), TreeKind::Declared).unwrap();
    tree.materialize(&artifact, Path::new("data")).unwrap();
    for relative in ["file", "alias"] {
        let metadata =
            std::fs::symlink_metadata(directory.path().join("artifacts/data").join(relative))
                .unwrap();
        assert_eq!(metadata.mode() & 0o7777, 0o751);
    }
    for relative in ["sym", "sym-alias"] {
        assert!(
            std::fs::symlink_metadata(directory.path().join("artifacts/data").join(relative))
                .unwrap()
                .is_symlink()
        );
    }
}

#[test]
fn historical_missing_timestamp_does_not_acquire_host_stat_authority() {
    let mut artifact = crate::runs::trial::artifact::tree::tests::artifact(
        &[(b"file", b'0', 0o644, b"original")],
        false,
        false,
        "data",
    );
    let ArtifactOutcome::Collected { payload } = &mut artifact.outcome else {
        panic!("unexpected test case")
    };
    Arc::get_mut(payload).unwrap().archive.members[0].mtime = None;
    let projected =
        crate::runs::trial::artifact::projection::prepare_verifier_artifacts(&[artifact]).unwrap();
    assert!(projected.uploads.is_empty());
    assert_eq!(
        projected.issues,
        [crate::runs::trial::ArtifactTransferIssue::Unavailable {
            ordinal: 0,
            cause: crate::runs::trial::ArtifactTransferCause::TimestampProvenanceUnavailable,
        }]
    );
}

#[test]
fn copy_invalid_timestamp_fails_before_writing_that_member_body() {
    let mut artifact = captured(&serde_json::json!({"recipe": [
        {"path": ".", "kind": "directory", "pax_mtime": "1", "body": ""},
        {"path": "before", "kind": "file", "pax_mtime": "2", "body": "A"},
        {"path": "bad", "kind": "file", "pax_mtime": "nan", "body": "B"},
    ]}));
    artifact.declaration = ArtifactSpec::collected("/data".into(), Some("data".into()), vec![]);
    let directory = tempfile::tempdir().unwrap();
    let mut tree = Tree::create(directory.path(), TreeKind::Declared).unwrap();
    let error = tree.materialize(&artifact, Path::new("data")).unwrap_err();
    assert!(is_conversion_failure(&error));
    assert_eq!(
        std::fs::read(directory.path().join("artifacts/data/before")).unwrap(),
        b"A"
    );
    assert!(std::fs::symlink_metadata(directory.path().join("artifacts/data/bad")).is_err());
    let projected =
        crate::runs::trial::artifact::projection::prepare_verifier_artifacts(&[artifact]).unwrap();
    assert_eq!(
        projected.applications,
        [crate::runs::trial::artifact::projection::HostApplication::FailedPrefix]
    );
}

#[test]
fn real_copy_producer_truncates_without_erasing_data_host_precision() {
    for (data_route, original, expected_host, expected_wire) in [
        (
            true,
            "1700000000.123456789",
            (1_700_000_000, 123_456_716),
            "1700000000.000000000",
        ),
        (
            false,
            "1700000000.123456789",
            (1_700_000_000, 0),
            "1700000000.000000000",
        ),
        (true, "-0.000000001", (-1, 999_999_999), "0.000000000"),
        (false, "-0.000000001", (0, 0), "0.000000000"),
        (
            false,
            "9223372036.999999999",
            (9_223_372_036, 0),
            "9223372036.000000000",
        ),
    ] {
        let mut artifact = captured(&serde_json::json!({"recipe": [
            {"path": ".", "kind": "directory", "pax_mtime": "1", "body": ""},
            {"path": "file", "kind": "file", "pax_mtime": original, "body": "A"},
        ]}));
        if !data_route {
            artifact.declaration =
                ArtifactSpec::collected("/data".into(), Some("data".into()), vec![]);
        }
        let directory = tempfile::tempdir().unwrap();
        let mut tree = Tree::create(directory.path(), TreeKind::Declared).unwrap();
        tree.materialize(&artifact, Path::new("data")).unwrap();
        let stat = std::fs::symlink_metadata(directory.path().join("artifacts/data/file")).unwrap();
        assert_eq!((stat.mtime(), stat.mtime_nsec()), expected_host);
        let mut bytes = Vec::new();
        tree.write_final_archive(Path::new("data"), Path::new("data"), &mut bytes)
            .unwrap();
        let mut archive = tar::Archive::new(bytes.as_slice());
        let mut seen = false;
        for member in archive.entries().unwrap() {
            let mut member = member.unwrap();
            if member.path_bytes().as_ref() != b"data/file" {
                continue;
            }
            let extensions = member.pax_extensions().unwrap().unwrap();
            let mtime = extensions
                .map(|field| field.unwrap())
                .find(|field| field.key_bytes() == b"mtime")
                .unwrap();
            assert_eq!(mtime.value_bytes(), expected_wire.as_bytes());
            seen = true;
        }
        assert!(seen);
    }
}

#[test]
fn directory_order_matches_python_surrogateescape_not_raw_byte_order() {
    assert!(directory_order(b"\xff").unwrap() < directory_order("\u{10000}".as_bytes()).unwrap());
}
