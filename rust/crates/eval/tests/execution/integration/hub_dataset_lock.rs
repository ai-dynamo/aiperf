// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Source-neutral release and acquired-subset contract controls.

use crate::model::wire::dataset::{
    AcquiredDatasetMember, DatasetLockV2, DatasetProvenance, DatasetRelease, DatasetReleaseMember,
    DatasetTaskSource,
};
use aiperf_core::digest::artifact_digest::ArtifactDigest;

fn release() -> DatasetRelease {
    DatasetRelease::new(
        "synthetic".to_owned(),
        "1.0".to_owned(),
        DatasetProvenance::Hub {
            service: "https://registry.example.invalid".to_owned(),
        },
        ["zeta", "alpha", "beta"]
            .into_iter()
            .enumerate()
            .map(|(ordinal, name)| DatasetReleaseMember {
                ordinal: ordinal as u32,
                name: name.to_owned(),
                root_filter_name: None,
                source: DatasetTaskSource::Git {
                    url: "https://example.invalid/tasks.git".to_owned(),
                    commit: "a".repeat(40),
                    path: format!("datasets/synthetic/{name}"),
                },
            })
            .collect(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap()
}

fn acquired(release: &DatasetRelease, ordinal: u32) -> AcquiredDatasetMember {
    AcquiredDatasetMember {
        ordinal,
        name: release.members()[ordinal as usize].name.clone(),
        harbor_sha256: "b".repeat(64),
        source_digest: ArtifactDigest::from_bytes(b"source"),
        normalized_package_digest: ArtifactDigest::from_bytes(b"normalized"),
    }
}

#[test]
fn resolution_is_not_acquisition_and_selection_is_in_registry_order() {
    let release = release();
    let selection = release.select_ordinals(&[0, 2], None).unwrap();
    assert_eq!(selection.ordinals(), &[0, 2]);
    let lock = DatasetLockV2::new(
        release.clone(),
        selection.clone(),
        vec![acquired(&release, 0), acquired(&release, 2)],
    )
    .unwrap();
    assert_eq!(lock.release().members().len(), 3);
    assert_eq!(lock.acquired().len(), 2);
    assert!(lock.member(1).is_none());
    assert_eq!(lock.selection(), &selection);
    let bytes = lock.to_json_bytes().unwrap();
    assert_eq!(DatasetLockV2::from_json_bytes(&bytes).unwrap(), lock);
    assert_eq!(lock.to_json_bytes().unwrap(), bytes);
    let executable =
        crate::model::wire::executable_dataset::ExecutableDatasetLock::from_json_bytes(&bytes)
            .unwrap();
    assert_eq!(executable.digest_sha256(), lock.digest_sha256());
    assert_eq!(executable.to_json_bytes().unwrap(), bytes);
    assert_eq!(
        executable
            .selection_identity_for(&["zeta".into(), "beta".into()])
            .unwrap(),
        selection.digest_sha256()
    );
    assert!(
        executable
            .selection_identity_for(&["zeta".into(), "alpha".into()])
            .is_err()
    );
    assert!(
        executable
            .selection_identity_for(&["beta".into(), "zeta".into()])
            .is_err()
    );
}

#[test]
fn incomplete_extra_and_misordered_acquisition_receipts_refuse() {
    let release = release();
    let selection = release.select_ordinals(&[2], None).unwrap();
    assert!(DatasetLockV2::new(release.clone(), selection.clone(), Vec::new()).is_err());
    assert!(
        DatasetLockV2::new(
            release.clone(),
            selection.clone(),
            vec![acquired(&release, 2), acquired(&release, 0)],
        )
        .is_err()
    );
    assert!(DatasetLockV2::new(release.clone(), selection, vec![acquired(&release, 0)]).is_err());
    let selection = release.select_ordinals(&[0, 1, 2], None).unwrap();
    assert!(
        DatasetLockV2::new(
            release.clone(),
            selection,
            vec![
                acquired(&release, 2),
                acquired(&release, 1),
                acquired(&release, 0)
            ],
        )
        .is_err()
    );
}

#[test]
fn release_snapshot_and_executable_content_tampering_refuse() {
    let release = release();
    let bytes = release.to_json_bytes().unwrap();
    let reopened = DatasetRelease::from_json_bytes(&bytes).unwrap();
    assert_eq!(reopened, release);
    let mut value: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    value["members"][0]["source"]["commit"] = serde_json::json!("c".repeat(40));
    assert!(DatasetRelease::from_json_bytes(&serde_json::to_vec(&value).unwrap()).is_err());

    let selection = release.select_ordinals(&[1], None).unwrap();
    let lock = DatasetLockV2::new(release.clone(), selection, vec![acquired(&release, 1)]).unwrap();
    let mut value: serde_json::Value =
        serde_json::from_slice(&lock.to_json_bytes().unwrap()).unwrap();
    value["acquired"][0]["harbor_sha256"] = serde_json::json!("d".repeat(64));
    assert!(DatasetLockV2::from_json_bytes(&serde_json::to_vec(&value).unwrap()).is_err());
    value["surprise"] = serde_json::json!(true);
    assert!(DatasetLockV2::from_json_bytes(&serde_json::to_vec(&value).unwrap()).is_err());
}

#[test]
fn sampling_uses_resolved_metadata_not_download_state() {
    let release = release();
    let selected = release.select_ordinals(&[0, 1, 2], Some(2)).unwrap();
    let reopened = DatasetRelease::from_json_bytes(&release.to_json_bytes().unwrap()).unwrap();
    assert_eq!(
        selected,
        reopened.select_ordinals(&[0, 1, 2], Some(2)).unwrap()
    );
    assert!(release.select_ordinals(&[0, 1, 2], Some(0)).is_err());
    assert!(release.select_ordinals(&[0, 1, 2], Some(4)).is_err());
    assert!(release.select_ordinals(&[3], None).is_err());
    assert!(release.select_ordinals(&[1, 1], None).is_err());
}

#[test]
fn package_registry_assertion_must_match_computed_task_content() {
    let expected = "b".repeat(64);
    let release = DatasetRelease::new(
        "example/suite".to_owned(),
        format!("sha256:{}", "f".repeat(64)),
        DatasetProvenance::Package {
            service: "https://packages.example.invalid".to_owned(),
            content_hash: "f".repeat(64),
            revision: Some(3),
        },
        vec![DatasetReleaseMember {
            ordinal: 0,
            name: "task".to_owned(),
            root_filter_name: None,
            source: DatasetTaskSource::Package {
                name: "example/task".to_owned(),
                content_hash: expected,
            },
        }],
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    let selection = release.select_ordinals(&[0], None).unwrap();
    let member = acquired(&release, 0);
    assert!(DatasetLockV2::new(release.clone(), selection.clone(), vec![member.clone()]).is_ok());
    let mut mismatched = member;
    mismatched.harbor_sha256 = "c".repeat(64);
    assert!(DatasetLockV2::new(release, selection, vec![mismatched]).is_err());
}

#[test]
fn harbor_task_names_do_not_impose_an_ascii_identifier_alphabet() {
    for name in ["vue.$destroy", "tâche", "-task", "task name"] {
        assert!(crate::model::wire::dataset::validate_task_name(name).is_ok());
    }
    for name in ["../task", "task/name", "task\\name", ".", ".."] {
        assert!(crate::model::wire::dataset::validate_task_name(name).is_err());
    }
}

#[test]
fn hostile_identity_paths_urls_and_unpinned_git_ref_refuse() {
    for path in ["../escape", "/absolute", "x//y", "x/./y", "C:drive", "x\\y"] {
        assert!(
            crate::model::wire::dataset::validate_path(path).is_err(),
            "{path}"
        );
    }
    for url in [
        "http://example.invalid/tasks.git",
        "https://secret@example.invalid/tasks.git",
        "https://example.invalid/tasks.git?token=secret",
        "https://example.invalid/tasks.git#ref",
        "file:///tmp/tasks",
    ] {
        assert!(crate::model::wire::dataset::validate_url(url).is_err());
    }
    let original = release();
    let mut members = original.members().to_vec();
    let DatasetTaskSource::Git { commit, .. } = &mut members[0].source else {
        unreachable!()
    };
    *commit = "HEAD".to_owned();
    assert!(
        DatasetRelease::new(
            original.name().to_owned(),
            original.version().to_owned(),
            original.provenance().clone(),
            members,
            Vec::new(),
            Vec::new(),
        )
        .is_err()
    );
}
