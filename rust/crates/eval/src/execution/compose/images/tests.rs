// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Held DATA controls, not genuine provider capture, import or publication proof.

use std::io::{Seek, SeekFrom, Write};

use crate::model::wire::agent_stage::AgentStageTask;

use crate::execution::contracts::{
    compose_images::{
        ComposeImageAcquisitionContext, ComposeImageConfiguration,
        ComposeImageConfigurationUnobserved, ComposeImageInstanceBinding,
        ComposeImagePayloadDescriptor, ComposeServiceImageBinding,
        inventory::{
            ComposeImageInputInventory, ComposeServiceImageContext, ComposeServiceImageInputs,
        },
    },
    execution::DockerImageSelection,
};

use super::*;

fn held(bytes: &[u8]) -> Arc<File> {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(bytes).unwrap();
    Arc::new(file)
}

fn identity(bytes: &[u8]) -> ArtifactCaptureFileIdentity {
    ArtifactCaptureFileIdentity {
        length: bytes.len() as u64,
        sha256: Sha256::digest(bytes).into(),
    }
}

pub(crate) fn change_archive(payloads: &ComposeImagePayloads) {
    let mut writer = payloads.files[0].archive.try_clone().unwrap();
    writer.seek(SeekFrom::Start(0)).unwrap();
    writer.write_all(b"changed private payload").unwrap();
}

pub(crate) fn fixture() -> (ComposeImagePayloads, Vec<u8>) {
    let configuration = b"configuration DATA, not an actual image fixture";
    let archive: Vec<u8> = (0..(READ_CHUNK_BYTES * 3 + 17))
        .map(|index| (index % 251) as u8)
        .collect();
    let descriptor = ComposeImageHandoffDescriptor::new(
        AgentStageTask {
            name: "private-original-member".into(),
            ordinal: 7,
            source_digest: "a".repeat(64),
            normalized_package_digest: "b".repeat(64),
            harbor_sha256: String::new(),
            lock_sha256: String::new(),
            selection_sha256: String::new(),
        },
        "c".repeat(64),
        ComposeImageInputInventory {
            project: "original-project".into(),
            services: vec![ComposeServiceImageInputs {
                context: ComposeServiceImageContext {
                    service: "main".into(),
                    role: crate::execution::contracts::compose_images::ComposeImageSourceRole::Service,
                    source_reference: None,
                    requested_platform: None,
                },
                acquired: Vec::new(),
                instances: Vec::new(),
            }],
            unbound_instances: Vec::new(),
        },
        vec![ComposeImagePayloadDescriptor {
            acquisition: ComposeImageAcquisitionContext {
                image_id: format!("sha256:{}", "d".repeat(64)),
                requested_platform: Some(String::new()),
                daemon_api_version: Some("1.48".into()),
            },
            selection: Some(
                DockerImageSelection::new(
                    format!("sha256:{}", "d".repeat(64)),
                    String::new(),
                    "/work".into(),
                    None,
                    None,
                )
                .unwrap(),
            ),
            configuration: ComposeImageConfiguration::Known {
                identity: identity(configuration),
            },
            index: None,
            archive: identity(&archive),
        }],
        vec![ComposeServiceImageBinding {
            service: "main".into(),
            source_role: crate::execution::contracts::compose_images::ComposeImageSourceRole::Service,
            source_reference: None,
            acquired_payloads: vec![0],
            instances: vec![ComposeImageInstanceBinding {
                instance: 0,
                payload: 0,
            }],
        }],
    )
    .unwrap();
    let retained = ComposeImagePayloads::retain(
        descriptor,
        vec![ComposeImageFiles {
            configuration: Some(held(configuration)),
            index: None,
            archive: held(&archive),
        }],
    )
    .unwrap();
    (retained, archive)
}

#[test]
fn complete_held_bytes_verify_without_serialized_files_or_private_debug_values() {
    let (retained, expected) = fixture();
    retained.verify_bytes(|| Ok(())).unwrap();
    let mut reader = retained.archive_reader(0).unwrap();
    let mut actual = Vec::new();
    reader.read_to_end(&mut actual).unwrap();
    assert_eq!(actual, expected);
    let debug = format!("{retained:?}");
    assert!(!debug.contains("private-original-member"));
    assert!(!debug.contains("sha256:"));
    let serialized = serde_json::to_value(retained.descriptor()).unwrap();
    assert!(serialized.get("files").is_none());
    assert!(serialized.get("runtime").is_none());
    assert!(serialized.get("payload_bytes").is_none());
}

#[test]
fn complete_authentication_mints_a_data_only_fence_consumer() {
    let (retained, expected) = fixture();
    let authenticated = retained.authenticate(|| Ok(())).unwrap();
    assert_eq!(
        authenticated.descriptor().inventory.project,
        "original-project"
    );
    let mut archive = authenticated.archive_reader(0).unwrap();
    let mut bytes = Vec::new();
    archive.read_to_end(&mut bytes).unwrap();
    assert_eq!(bytes, expected);
    let debug = format!("{authenticated:?}");
    assert!(!debug.contains("private-original-member"));
    assert!(!debug.contains("sha256:"));
}

#[test]
fn failed_authentication_never_mints_a_fence_consumer() {
    let (retained, _) = fixture();
    change_archive(&retained);
    assert!(retained.authenticate(|| Ok(())).is_err());
}

#[test]
fn independent_positional_readers_ignore_shared_file_cursors() {
    let (retained, expected) = fixture();
    let clone = retained.clone();
    let mut shared_cursor = retained.files[0].archive.try_clone().unwrap();
    shared_cursor.seek(SeekFrom::Start(91)).unwrap();
    let mut first = retained.archive_reader(0).unwrap();
    let mut second = clone.archive_reader(0).unwrap();
    let mut prefix = [0_u8; 13];
    first.read_exact(&mut prefix).unwrap();
    assert_eq!(prefix, expected[..13]);
    second.read_exact(&mut prefix).unwrap();
    assert_eq!(prefix, expected[..13]);
    shared_cursor.seek(SeekFrom::Start(117)).unwrap();
    let mut remaining = Vec::new();
    first.read_to_end(&mut remaining).unwrap();
    assert_eq!(remaining, expected[13..]);
    assert_eq!(shared_cursor.stream_position().unwrap(), 117);
    remaining.clear();
    second.read_to_end(&mut remaining).unwrap();
    assert_eq!(remaining, expected[13..]);
}

#[test]
fn retained_length_alone_does_not_authenticate_same_length_changed_bytes() {
    let (retained, _) = fixture();
    let mut writer = retained.files[0].archive.try_clone().unwrap();
    writer.seek(SeekFrom::Start(0)).unwrap();
    writer.write_all(b"changed private payload").unwrap();
    let same_length =
        ComposeImagePayloads::retain(retained.descriptor.clone(), retained.files.clone()).unwrap();
    let error = same_length.verify_bytes(|| Ok(())).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(!error.to_string().contains("private payload"));
    assert!(!error.to_string().contains("private-original-member"));
}

#[test]
fn mismatched_count_length_and_growth_refuse_without_path_reopening() {
    let (retained, _) = fixture();
    assert!(ComposeImagePayloads::retain(retained.descriptor.clone(), Vec::new()).is_err());
    let mut shortened = retained.descriptor.clone();
    shortened.payloads[0].archive.length -= 1;
    assert!(ComposeImagePayloads::retain(shortened, retained.files.clone()).is_err());
    let mut reader = retained.archive_reader(0).unwrap();
    retained.files[0].archive.set_len(1).unwrap();
    assert!(reader.read_to_end(&mut Vec::new()).is_err());
    retained.files[0]
        .archive
        .set_len(retained.descriptor.payloads[0].archive.length + 1)
        .unwrap();
    assert!(retained.archive_reader(0).is_err());
    assert!(retained.configuration_reader(usize::MAX).is_err());
}

#[test]
fn unobserved_configuration_keeps_complete_index_and_archive_without_fake_config() {
    let (retained, expected) = fixture();
    let index = b"complete exported index DATA, not an actual OCI fixture";
    let mut descriptor = retained.descriptor.clone();
    descriptor.payloads[0].configuration = ComposeImageConfiguration::Unobserved {
        reason: ComposeImageConfigurationUnobserved::MultipleConfigurationsWithoutSelectionEvidence,
    };
    descriptor.payloads[0].index = Some(identity(index));
    let mut files = retained.files.clone();
    files[0].configuration = None;
    files[0].index = Some(held(index));
    let unobserved = ComposeImagePayloads::retain(descriptor, files).unwrap();
    assert!(unobserved.configuration_reader(0).unwrap().is_none());
    let mut actual_index = Vec::new();
    unobserved
        .index_reader(0)
        .unwrap()
        .unwrap()
        .read_to_end(&mut actual_index)
        .unwrap();
    assert_eq!(actual_index, index);
    let mut actual_archive = Vec::new();
    unobserved
        .archive_reader(0)
        .unwrap()
        .read_to_end(&mut actual_archive)
        .unwrap();
    assert_eq!(actual_archive, expected);
    unobserved.verify_bytes(|| Ok(())).unwrap();
    change_archive(&unobserved);
    assert!(unobserved.verify_bytes(|| Ok(())).is_err());
}

#[test]
fn acquired_data_without_selected_runtime_facts_keeps_checked_archive_bytes() {
    let (retained, expected) = fixture();
    let mut descriptor = retained.descriptor.clone();
    descriptor.payloads[0].selection = None;
    descriptor.services[0].instances.clear();
    let acquired = ComposeImagePayloads::retain(descriptor, retained.files.clone()).unwrap();
    acquired.verify_bytes(|| Ok(())).unwrap();
    assert!(acquired.descriptor().payloads[0].selection.is_none());
    assert!(
        acquired.descriptor().payloads[0]
            .configuration
            .observed_identity()
            .is_some()
    );
    let mut bytes = Vec::new();
    acquired
        .archive_reader(0)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    assert_eq!(bytes, expected);
    change_archive(&acquired);
    assert!(acquired.verify_bytes(|| Ok(())).is_err());
}

#[test]
fn known_wrong_or_mismatched_configuration_data_does_not_become_unobserved() {
    let (retained, _) = fixture();
    let mut wrong = retained.descriptor.clone();
    wrong.payloads[0].configuration = ComposeImageConfiguration::Known {
        identity: ArtifactCaptureFileIdentity {
            length: retained.files[0]
                .configuration
                .as_ref()
                .unwrap()
                .metadata()
                .unwrap()
                .len(),
            sha256: [42; 32],
        },
    };
    let known_wrong = ComposeImagePayloads::retain(wrong, retained.files.clone()).unwrap();
    assert!(known_wrong.verify_bytes(|| Ok(())).is_err());
    let mut unobserved = retained.descriptor.clone();
    unobserved.payloads[0].configuration = ComposeImageConfiguration::Unobserved {
        reason: ComposeImageConfigurationUnobserved::DaemonApiTooOld,
    };
    assert!(ComposeImagePayloads::retain(unobserved, retained.files.clone()).is_err());
    let mut missing = retained.files.clone();
    missing[0].configuration = None;
    assert!(ComposeImagePayloads::retain(retained.descriptor.clone(), missing).is_err());
}

#[test]
fn bounded_reads_and_caller_checkpoints_do_not_add_image_size_limits() {
    let (retained, expected) = fixture();
    let mut reader = retained.archive_reader(0).unwrap();
    let mut output = vec![0_u8; expected.len()];
    assert_eq!(reader.read(&mut output).unwrap(), READ_CHUNK_BYTES);
    assert_eq!(&output[..READ_CHUNK_BYTES], &expected[..READ_CHUNK_BYTES]);
    let mut checkpoints = 0;
    let error = retained
        .verify_bytes(|| {
            checkpoints += 1;
            if checkpoints == 2 {
                Err(io::ErrorKind::Interrupted.into())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::Interrupted);
    assert_eq!(checkpoints, 2);
    // A caller checkpoint control is not proof of actual runtime/reaper cancellation.
    retained.verify_bytes(|| Ok(())).unwrap();
}
