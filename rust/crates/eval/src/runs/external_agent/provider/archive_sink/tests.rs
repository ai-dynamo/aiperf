// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sink staging and held-destination publication controls, not CLI, retirement
//! or SDK proof.

use super::super::invocation::archive::ProviderOutputObservation;
use super::*;

mod claude_fidelity;
use crate::model::wire::task::protocol::TransferMember;

const SELECTION: ProviderArchiveSelection = ProviderArchiveSelection {
    source: "projects",
    destination: "native/projects",
};

fn member(path: &str, kind: MemberKind, bytes: &[u8]) -> PrivateArchiveMember {
    PrivateArchiveMember {
        member: TransferMember {
            path: path.into(),
            kind,
            mode: 0o751,
            length: bytes.len() as u64,
            sha256: if kind == MemberKind::Dir {
                [0; 32]
            } else {
                Sha256::digest(bytes).into()
            },
        },
        uid: 1234,
        gid: 5678,
        modified_seconds: -1,
        modified_nanoseconds: 500_000_000,
    }
}

fn private(bytes: &[u8]) -> File {
    let mut file = anonymous_file().unwrap();
    file.write_all(bytes).unwrap();
    file.sync_all().unwrap();
    file
}

fn contents(file: &File, length: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    Slice {
        file,
        position: 0,
        end: length,
    }
    .read_to_end(&mut bytes)
    .unwrap();
    bytes
}

#[tokio::test]
async fn readiness_refusal_never_reads_or_projects_with_empty_private_values() {
    let named = tempfile::NamedTempFile::new().unwrap();
    let snapshot = PrivateRootArchive::untrusted_data(
        vec![],
        named.as_file().try_clone().unwrap(),
        vec![],
        vec![],
    );
    let error =
        ProviderArchiveError::Source(crate::model::wire::task::runtime::TaskRuntimeError::Identity);
    let mut sink = ProviderArtifactArchive::from_readiness(Err(error));
    assert_eq!(sink.preserve(&SELECTION, &snapshot).await, Err(error));
    assert_eq!(
        sink.finish(&ProviderArchiveObservations::default()).await,
        Err(error)
    );
    assert!(sink.stage.file.is_none());
    assert!(sink.destination.is_none());
    assert!(sink.stage.members.is_empty());
}

#[test]
fn projection_preserves_raw_source_and_native_metadata_without_public_fingerprints() {
    let json = br#"{"version":1,"secret":"token"}"#;
    let link = b"../token/raw";
    let raw = [json.as_slice(), link.as_slice()].concat();
    let input = private(&raw);
    let members = vec![
        member("projects", MemberKind::Dir, b""),
        member("projects/token.json", MemberKind::File, json),
        member("projects/link", MemberKind::Symlink, link),
    ];
    let mut stage = Stage::default();
    stage
        .preserve(
            &SELECTION,
            &input,
            &members,
            &SecretValues::new(["token".into(), "1".into()]),
        )
        .unwrap();
    assert_eq!(contents(&input, raw.len() as u64), raw);
    let public = serde_json::to_value(stage.members[1].projection.as_ref().unwrap()).unwrap();
    assert!(public.get("original_sha256").is_none());
    let tar = stage.tar().unwrap();
    let mut archive = tar::Archive::new(Slice {
        file: &tar,
        position: 0,
        end: tar.metadata().unwrap().len(),
    });
    let mut seen_json = false;
    let mut seen_link = false;
    for entry in archive.entries().unwrap() {
        let mut entry = entry.unwrap();
        assert_eq!(entry.header().mode().unwrap(), 0o751);
        assert_eq!(entry.header().uid().unwrap(), 1234);
        assert_eq!(entry.header().gid().unwrap(), 5678);
        assert!(!String::from_utf8_lossy(&entry.path_bytes()).contains("token"));
        let mut saw_mtime = false;
        for extension in entry.pax_extensions().unwrap().unwrap() {
            let extension = extension.unwrap();
            if extension.key_bytes() == b"mtime" {
                assert_eq!(extension.value_bytes(), b"-0.5");
                saw_mtime = true;
            }
        }
        assert!(saw_mtime);
        if entry.header().entry_type().is_file() {
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            let value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(value["version"], 1);
            assert_ne!(value["secret"], "token");
            seen_json = true;
        } else if entry.header().entry_type().is_symlink() {
            let target = entry.link_name_bytes().unwrap();
            assert!(!target.windows(5).any(|window| window == b"token"));
            assert!(target.starts_with(b"../"));
            seen_link = true;
        }
    }
    assert!(seen_json && seen_link);
}

#[test]
fn collision_renames_keep_children_under_the_same_projected_parent() {
    let marker = aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE;
    let members = vec![
        member("projects/token", MemberKind::Dir, b""),
        member("projects/token/child", MemberKind::File, b"{}"),
        member(&format!("projects/{marker}"), MemberKind::Dir, b""),
    ];
    let paths = safe_paths(&SELECTION, &members, &SecretValues::new(["token".into()])).unwrap();
    assert_ne!(paths[0], paths[2]);
    assert_eq!(paths[1], format!("{}/child", paths[0]));
    assert_eq!(paths[2], format!("native/projects/{marker}"));
}

#[tokio::test]
async fn slash_spanning_credentials_are_absent_from_public_paths_and_manifest() {
    let marker = aiperf_core::model::exchange::redact::ENV_REDACTED_VALUE;
    let snapshot = PrivateRootArchive::untrusted_data(
        vec![
            member("projects/foo", MemberKind::Dir, b""),
            member("projects/foo/bar", MemberKind::Dir, b""),
            member("projects/foo/bar/session.json", MemberKind::File, b"{}"),
            member(&format!("projects/{marker}"), MemberKind::Dir, b""),
        ],
        private(b"{}"),
        vec![],
        vec![],
    );
    let directory = tempfile::tempdir().unwrap();
    let held =
        aiperf_core::fsio::artifact_file::open_directory_no_follow(directory.path()).unwrap();
    let mut sink = ProviderArtifactArchive::new(&held, SecretValues::new(["foo/bar".into()]));
    sink.preserve(&SELECTION, &snapshot).await.unwrap();
    assert_eq!(
        sink.stage.members[2].path,
        format!("{}/session.json", sink.stage.members[1].path)
    );
    assert_ne!(sink.stage.members[1].path, sink.stage.members[3].path);
    sink.finish(&ProviderArchiveObservations::default())
        .await
        .unwrap();
    assert_eq!(contents(&snapshot.payload, 2), b"{}");
    let manifest = std::fs::read(directory.path().join(MANIFEST)).unwrap();
    assert!(!manifest.windows(7).any(|window| window == b"foo/bar"));
    let mut archive = tar::Archive::new(File::open(directory.path().join(ARCHIVE)).unwrap());
    for entry in archive.entries().unwrap() {
        assert!(
            !entry
                .unwrap()
                .path_bytes()
                .windows(7)
                .any(|window| window == b"foo/bar")
        );
    }
}

#[test]
fn staged_mutation_and_wrong_publication_digest_are_mandatory_boundaries() {
    let mut stage = Stage::default();
    let raw = private(b"{}");
    stage
        .output(
            PublicOutputKind::Generic,
            "codex.txt",
            &raw,
            2,
            Sha256::digest(b"{}").into(),
            &SecretValues::default(),
        )
        .unwrap();
    write_at(stage.file.as_ref().unwrap(), b"[]", 0).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let held =
        aiperf_core::fsio::artifact_file::open_directory_no_follow(directory.path()).unwrap();
    let error = publish(
        &held,
        "codex.txt",
        stage.file.as_ref().unwrap(),
        0,
        2,
        stage.outputs[0].projection.persisted_sha256,
    )
    .unwrap_err();
    assert_eq!(
        classify_publication(&error),
        ProviderArchiveError::Persistence
    );
    assert!(!directory.path().join("codex.txt").exists());
}

#[test]
fn raw_source_digest_mismatch_and_named_private_input_are_rejected() {
    let raw = private(b"{}");
    let mut record = member("projects/session", MemberKind::File, b"{}");
    record.member.sha256 = [7; 32];
    assert!(
        Stage::default()
            .preserve(&SELECTION, &raw, &[record], &SecretValues::default())
            .is_err()
    );
    let named = tempfile::NamedTempFile::new().unwrap();
    assert!(require_private(named.as_file()).is_err());
}

#[test]
fn public_only_io_provenance_does_not_downgrade_unqualified_boundaries() {
    assert_eq!(
        classify(public_io(io::Error::from(io::ErrorKind::PermissionDenied))),
        ProviderArchiveError::PublicArtifact
    );
    assert_eq!(
        classify(io::Error::from(io::ErrorKind::PermissionDenied)),
        ProviderArchiveError::Persistence
    );
    assert_eq!(
        classify(public_io(io::Error::from_raw_os_error(28))),
        ProviderArchiveError::Unavailable
    );
    let public = public_publication(io::Error::from(io::ErrorKind::ReadOnlyFilesystem).into());
    assert_eq!(
        classify_publication(&public),
        ProviderArchiveError::PublicArtifact
    );
    let direct_public = anyhow::Error::from(io::Error::from(io::ErrorKind::PermissionDenied));
    assert_eq!(
        classify_publication(&direct_public),
        ProviderArchiveError::PublicArtifact
    );
    let nested = anyhow::Error::from(io::Error::new(
        io::ErrorKind::PermissionDenied,
        io::Error::from_raw_os_error(28),
    ));
    assert_eq!(
        classify_publication(&nested),
        ProviderArchiveError::Persistence
    );
    let collision = public_publication(io::Error::from(io::ErrorKind::AlreadyExists).into());
    assert_eq!(
        classify_publication(&collision),
        ProviderArchiveError::Persistence
    );
}

#[test]
fn only_direct_resource_errno_is_optional() {
    assert_eq!(
        classify(io::Error::from_raw_os_error(28)),
        ProviderArchiveError::Unavailable
    );
    let wrapped = io::Error::other(io::Error::from_raw_os_error(28));
    assert_eq!(classify(wrapped), ProviderArchiveError::Persistence);
    assert_eq!(classify(invalid()), ProviderArchiveError::Persistence);
    assert_eq!(pax_mtime(-1, 1).unwrap(), "-0.999999999");
    assert_eq!(pax_mtime(1, 1).unwrap(), "1.000000001");
}

#[tokio::test]
async fn held_destination_output_and_manifest_survive_path_replacement() {
    let root = tempfile::tempdir().unwrap();
    let output = root.path().join("output");
    std::fs::create_dir(&output).unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(&output).unwrap();
    let original = root.path().join("original");
    std::fs::rename(&output, &original).unwrap();
    std::fs::create_dir(&output).unwrap();
    let mut sink = ProviderArtifactArchive::new(&held, SecretValues::new(["token".into()]));
    let json = b"{\"secret\":\"token\"}";
    sink.stage
        .output(
            PublicOutputKind::Generic,
            "claude-code.txt",
            &private(json),
            json.len() as u64,
            Sha256::digest(json).into(),
            &sink.secrets,
        )
        .unwrap();
    let observations = ProviderArchiveObservations {
        output: Some(ProviderOutputObservation {
            name: "claude-code.txt",
            bytes: json.len() as u64,
            includes_stderr: true,
            loss: Default::default(),
        }),
        unavailable_sources: vec!["projects"],
        ..Default::default()
    };
    sink.finish(&observations).await.unwrap();
    assert!(!output.join(MANIFEST).exists());
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(original.join(MANIFEST)).unwrap()).unwrap();
    assert_eq!(manifest["continuation_authority"], false);
    assert_eq!(manifest["original_output"]["includes_stderr"], true);
    assert_eq!(manifest["unavailable_sources"][0], "projects");
    let published = std::fs::read(original.join("claude-code.txt")).unwrap();
    assert!(!published.windows(5).any(|window| window == b"token"));
    assert!(
        manifest["files"][0]["projection"]
            .get("original_sha256")
            .is_none()
    );
}
