// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Correspondence controls use the actual original annotation publisher as their oracle.

use super::*;
use crate::model::wire::plan::ArtifactSpec;
use crate::runs::trial::{ArtifactKind, ArtifactOutcome, CollectedArtifact};

#[test]
fn consumed_association_bytes_match_the_original_archive_digest() {
    let (imported, core) =
        crate::execution::contracts::terminal_identity::test_support::terminal_association_fixture(
            false,
        );
    let source = TaskSourceIdentity::from_package(&imported, "original");
    let original = TerminalRunAssociation {
        schema: ASSOCIATION_SCHEMA.into(),
        plan_digest: ArtifactDigest::from_bytes(b"{}"),
        core,
        source: SourceIdentityWire::from(&source),
        image_ledger_entry: None,
        has_opaque_environment: false,
    };
    let bytes = serde_json::to_vec(&original).unwrap();
    let expected = ArtifactDigest::from_bytes(&bytes);
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("plan.json"), b"{}").unwrap();
    let owner = DirectRunOwner::acquire(root.path()).unwrap();
    owner.persist_terminal_association_bytes(&bytes).unwrap();
    assert!(read_original_terminal_association(&owner, Some(&expected)).is_ok());
    let mut replacement = bytes.clone();
    replacement.push(b'\n');
    std::fs::write(root.path().join("terminal-association.json"), replacement).unwrap();
    assert!(
        read_original_terminal_association(&owner, None).is_ok(),
        "same semantic JSON remains decodable"
    );
    assert!(
        read_original_terminal_association(&owner, Some(&expected)).is_err(),
        "replacement after archival verification cannot change the consumed original bytes"
    );
    std::fs::write(root.path().join("terminal-association.json"), bytes).unwrap();
    assert!(read_original_terminal_association(&owner, Some(&expected)).is_ok());
}

#[test]
fn annotations_preserve_original_known_and_unrecorded_provenance() {
    for presence in [None, Some(false), Some(true)] {
        for kind in [
            None,
            Some(ArtifactKind::File),
            Some(ArtifactKind::Directory),
        ] {
            for collision in [false, true] {
                let artifact = CollectedArtifact {
                    declaration: ArtifactSpec::collected(
                        "/work/answer".into(),
                        Some("answer".into()),
                        vec!["*.tmp".into()],
                    )
                    .with_service_presence(presence)
                    .unwrap(),
                    collection_kind: kind,
                    outcome: if collision {
                        ArtifactOutcome::Collision
                    } else {
                        ArtifactOutcome::Missing
                    },
                };
                let root = tempfile::tempdir().unwrap();
                let directory = std::fs::File::open(root.path()).unwrap();
                let annotations = crate::runs::trial::write_declared_artifacts_at(
                    &directory,
                    root.path(),
                    std::slice::from_ref(&artifact),
                )
                .unwrap();
                let original = &annotations[0];
                let decode =
                    |value| serde_json::from_value::<TerminalArtifactRecord>(value).unwrap();
                validate_annotation(&decode(original.clone()), &artifact).unwrap();
                let known = presence.is_some() && artifact.selected_kind().is_some();
                if known {
                    let mut erased = original.clone();
                    erased["exclude"] = serde_json::Value::Null;
                    assert!(validate_annotation(&decode(erased), &artifact).is_err());
                } else {
                    let mut invented = original.clone();
                    invented.as_object_mut().unwrap().remove("manifest");
                    invented.as_object_mut().unwrap().remove("cause");
                    invented["type"] = serde_json::json!("file");
                    invented["service"] = serde_json::Value::Null;
                    invented["exclude"] = serde_json::json!([]);
                    assert!(validate_annotation(&decode(invented), &artifact).is_err());
                }
                for cause in [
                    "declaration_provenance_unavailable",
                    "collection_kind_provenance_unavailable",
                ] {
                    let unavailable = serde_json::json!({
                        "source": original["source"], "destination": original["destination"],
                        "status": original["status"], "manifest":"unavailable", "cause":cause,
                        "trust":"untrusted",
                    });
                    let expected = !known && original["cause"] == cause;
                    assert_eq!(
                        validate_annotation(&decode(unavailable), &artifact).is_ok(),
                        expected
                    );
                }
                let mut impossible = original.clone();
                impossible["status"] =
                    serde_json::json!(if collision { "failed" } else { "empty" });
                assert!(validate_annotation(&decode(impossible), &artifact).is_err());
            }
        }
    }
}
