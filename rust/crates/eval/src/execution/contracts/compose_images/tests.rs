// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive image-data shape controls, not Compose acquisition or provider proof.

use super::*;
use crate::execution::contracts::compose_images::inventory::{
    ComposeImageInputInventory, ComposeImageInstanceObservation, ComposeServiceImageContext,
    ComposeServiceImageInputs,
};
use crate::model::wire::image::ImagePlatform;

fn inventory() -> ComposeImageInputInventory {
    let service = |name: &str,
                   role: ComposeImageSourceRole,
                   acquired: Vec<u64>,
                   instances: Vec<u64>| ComposeServiceImageInputs {
        context: ComposeServiceImageContext {
            service: name.into(),
            role,
            source_reference: None,
            requested_platform: None,
        },
        acquired: acquired
            .into_iter()
            .map(|id| ComposeImageAcquisitionContext {
                image_id: format!("sha256:{id:064x}"),
                requested_platform: None,
                daemon_api_version: Some("1.48".into()),
            })
            .collect(),
        instances: instances
            .into_iter()
            .enumerate()
            .map(|(ordinal, id)| ComposeImageInstanceObservation {
                service: name.into(),
                container_id: format!(
                    "{:064x}",
                    name.bytes()
                        .fold(0_u64, |value, byte| {
                            value.wrapping_mul(257).wrapping_add(u64::from(byte))
                        })
                        .wrapping_add(ordinal as u64)
                ),
                image_id: format!("sha256:{id:064x}"),
                state: "exited".into(),
            })
            .collect(),
    };
    ComposeImageInputInventory {
        project: "original-project".into(),
        services: vec![
            service("main", ComposeImageSourceRole::Service, vec![1], vec![1]),
            service(
                "peer",
                ComposeImageSourceRole::Service,
                vec![1, 2],
                vec![2, 1],
            ),
            service(
                "completed-job",
                ComposeImageSourceRole::Service,
                vec![1],
                vec![1],
            ),
            service(
                "built-without-instance",
                ComposeImageSourceRole::ProviderBacked,
                Vec::new(),
                Vec::new(),
            ),
            service(
                "dormant",
                ComposeImageSourceRole::ImageVolume,
                Vec::new(),
                Vec::new(),
            ),
        ],
        unbound_instances: vec![ComposeImageInstanceObservation {
            service: "unbound".into(),
            container_id: "b".repeat(64),
            image_id: format!("sha256:{:064x}", 2),
            state: "created".into(),
        }],
    }
}

fn payload(index: u8, architecture: Option<&str>) -> ComposeImagePayloadDescriptor {
    ComposeImagePayloadDescriptor {
        acquisition: ComposeImageAcquisitionContext {
            image_id: format!("sha256:{:064x}", index + 1),
            requested_platform: Some(String::new()),
            daemon_api_version: Some("1.48".into()),
        },
        selection: Some(
            DockerImageSelection::new(
                format!("sha256:{:064x}", index + 1),
                String::new(),
                "/work".into(),
                architecture.map(|architecture| ImagePlatform {
                    os: "linux".into(),
                    architecture: architecture.into(),
                    variant: None,
                }),
                None,
            )
            .unwrap(),
        ),
        // A local image selector is deliberately NOT used as this byte digest.
        configuration: ComposeImageConfiguration::Known {
            identity: ArtifactCaptureFileIdentity {
                length: 100,
                sha256: [index + 11; 32],
            },
        },
        index: Some(ArtifactCaptureFileIdentity {
            length: 200,
            sha256: [index + 31; 32],
        }),
        archive: ArtifactCaptureFileIdentity {
            length: 1024,
            sha256: [index + 21; 32],
        },
    }
}

fn service(
    name: &str,
    source_role: ComposeImageSourceRole,
    acquired: &[u64],
    instances: &[(u64, u64)],
) -> ComposeServiceImageBinding {
    ComposeServiceImageBinding {
        service: name.into(),
        source_role,
        source_reference: None,
        acquired_payloads: acquired.to_vec(),
        instances: instances
            .iter()
            .map(|(instance, payload)| ComposeImageInstanceBinding {
                instance: *instance,
                payload: *payload,
            })
            .collect(),
    }
}

fn descriptor() -> ComposeImageHandoffDescriptor {
    ComposeImageHandoffDescriptor::new(
        AgentStageTask {
            name: "original-member".into(),
            ordinal: 7,
            source_digest: "a".repeat(64),
            normalized_package_digest: "b".repeat(64),
            harbor_sha256: String::new(),
            lock_sha256: String::new(),
            selection_sha256: String::new(),
        },
        "c".repeat(64),
        inventory(),
        vec![payload(0, Some("amd64")), payload(1, Some("arm64"))],
        vec![
            service("main", ComposeImageSourceRole::Service, &[0], &[(0, 0)]),
            service(
                "peer",
                ComposeImageSourceRole::Service,
                &[0, 1],
                &[(0, 1), (1, 0)],
            ),
            service(
                "completed-job",
                ComposeImageSourceRole::Service,
                &[0],
                &[(0, 0)],
            ),
            service(
                "built-without-instance",
                ComposeImageSourceRole::ProviderBacked,
                &[1],
                &[],
            ),
            service("dormant", ComposeImageSourceRole::ImageVolume, &[], &[]),
        ],
    )
    .unwrap()
}

#[test]
fn descriptions_preserve_mixed_platforms_distinct_replicas_and_uninstantiated_services() {
    let original = descriptor();
    let bytes = serde_json::to_vec(&original).unwrap();
    let decoded: ComposeImageHandoffDescriptor = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(decoded, original);
    assert_ne!(decoded.payloads[0].selection, decoded.payloads[1].selection);
    assert_eq!(decoded.services[1].instances[0].payload, 1);
    assert_eq!(decoded.services[1].instances[1].payload, 0);
    assert!(decoded.services[3].instances.is_empty());
    assert_eq!(decoded.services[3].acquired_payloads, [1]);
    assert!(decoded.services[4].instances.is_empty());
    assert!(decoded.services[4].acquired_payloads.is_empty());
    assert_eq!(decoded.source.ordinal, 7);
    assert!(decoded.source.lock_sha256.is_empty());
    assert_eq!(
        decoded.inventory.services[3].context.role,
        ComposeImageSourceRole::ProviderBacked
    );
    assert_eq!(
        decoded.inventory.services[4].context.role,
        ComposeImageSourceRole::ImageVolume
    );
    // Instance coverage does not claim running handles, health or native execution.
    let value = serde_json::to_value(&decoded).unwrap();
    assert!(value["services"][2].get("running").is_none());
    assert!(value.get("runtime").is_none());
    assert!(value.get("payload_bytes").is_none());
}

#[test]
fn unknown_platform_and_large_service_names_are_not_replaced_or_capped() {
    let mut original = descriptor();
    original.payloads[0] = payload(0, None);
    let long_name = "valid-long-service-".repeat(4096);
    original.services[4].service = long_name.clone();
    original.inventory.services[4].context.service = long_name;
    original.validate().unwrap();
    let decoded: ComposeImageHandoffDescriptor =
        serde_json::from_slice(&serde_json::to_vec(&original).unwrap()).unwrap();
    assert!(
        decoded.payloads[0]
            .selection
            .as_ref()
            .unwrap()
            .observed_platform()
            .is_none()
    );
    assert_eq!(decoded.services[4].service, original.services[4].service);
}

#[test]
fn strict_decoding_requires_original_source_and_rejects_unknown_nested_fields() {
    let value = serde_json::to_value(descriptor()).unwrap();
    for pointer in [
        "",
        "/source",
        "/payloads/0",
        "/payloads/0/acquisition",
        "/payloads/0/selection",
        "/payloads/0/configuration",
        "/payloads/0/configuration/identity",
        "/payloads/0/index",
        "/payloads/0/archive",
        "/services/0",
        "/services/0/instances/0",
    ] {
        let mut extra = value.clone();
        extra
            .pointer_mut(pointer)
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("unexpected".into(), serde_json::json!(true));
        assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(extra).is_err());
    }
    for field in ["harbor_sha256", "lock_sha256", "selection_sha256"] {
        let mut missing = value.clone();
        missing["source"].as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(missing).is_err());
    }
    let mut unsupported = value;
    unsupported["schema"] = "unsupported".into();
    assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(unsupported).is_err());
}

#[test]
fn invalid_payload_references_and_duplicate_coverage_refuse_without_private_diagnostics() {
    type Mutation = fn(&mut ComposeImageHandoffDescriptor);
    let cases: [(Mutation, ComposeImageHandoffError); 7] = [
        (
            |data| data.topology_sha256.clear(),
            ComposeImageHandoffError::Topology,
        ),
        (
            |data| data.payloads[0].archive.length = 0,
            ComposeImageHandoffError::PayloadIdentity,
        ),
        (
            |data| data.services.push(data.services[0].clone()),
            ComposeImageHandoffError::DuplicateService,
        ),
        (
            |data| data.services[0].acquired_payloads.push(0),
            ComposeImageHandoffError::DuplicateAcquisition,
        ),
        (
            |data| {
                let duplicate = data.services[0].instances[0].clone();
                data.services[0].instances.push(duplicate);
            },
            ComposeImageHandoffError::DuplicateInstance,
        ),
        (
            |data| data.services[0].instances[0].payload = u64::MAX,
            ComposeImageHandoffError::PayloadReference,
        ),
        (
            |data| data.services[0].instances[0].payload = 1,
            ComposeImageHandoffError::UnobservedAcquisition,
        ),
    ];
    for (mutate, expected) in cases {
        let mut invalid = descriptor();
        mutate(&mut invalid);
        assert_eq!(invalid.validate(), Err(expected));
        let error = serde_json::from_slice::<ComposeImageHandoffDescriptor>(
            &serde_json::to_vec(&invalid).unwrap(),
        )
        .unwrap_err();
        assert!(!error.to_string().contains("original-member"));
        assert!(!error.to_string().contains("sha256:"));
    }
}

#[test]
fn unobserved_configuration_preserves_context_without_claiming_selected_child() {
    let mut original = descriptor();
    original.payloads[0].selection = payload(0, None).selection;
    original.payloads[0].acquisition.daemon_api_version = Some("1.47".into());
    original.payloads[0].configuration = ComposeImageConfiguration::Unobserved {
        reason: ComposeImageConfigurationUnobserved::MultipleConfigurationsWithoutSelectionEvidence,
    };
    let source_reference = "registry.example.invalid/image:authored".to_owned();
    original.services[0].source_reference = Some(source_reference.clone());
    original.inventory.services[0].context.source_reference = Some(source_reference);
    original.validate().unwrap();
    let decoded: ComposeImageHandoffDescriptor =
        serde_json::from_slice(&serde_json::to_vec(&original).unwrap()).unwrap();
    assert_eq!(decoded, original);
    assert!(
        decoded.payloads[0]
            .configuration
            .observed_identity()
            .is_none()
    );
    assert!(
        decoded.payloads[0]
            .selection
            .as_ref()
            .unwrap()
            .observed_platform()
            .is_none()
    );
    assert!(decoded.payloads[0].index.is_some());
    assert_eq!(decoded.payloads[0].archive, original.payloads[0].archive);
    assert_eq!(
        decoded.payloads[0]
            .acquisition
            .daemon_api_version
            .as_deref(),
        Some("1.47")
    );
    assert!(decoded.services[0].source_reference.is_some());
}

#[test]
fn unknown_and_wrong_configuration_shapes_are_not_interchangeable() {
    let original = serde_json::to_value(descriptor()).unwrap();
    let mut extra = original.clone();
    extra["payloads"][0]["configuration"]["state"] = "unobserved".into();
    extra["payloads"][0]["configuration"]["reason"] = "daemon_api_too_old".into();
    assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(extra).is_err());
    let mut bad = original.clone();
    bad["payloads"][0]["configuration"]["identity"]["length"] = 0.into();
    assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(bad).is_err());
    let mut bad_index = original.clone();
    bad_index["payloads"][0]["index"]["length"] = 0.into();
    assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(bad_index).is_err());
    for schema in [
        "aiperf.eval.compose-image-handoff/1",
        "aiperf.eval.compose-image-handoff/2",
        "aiperf.eval.compose-image-handoff/3",
    ] {
        let mut old_schema = original.clone();
        old_schema["schema"] = schema.into();
        assert!(serde_json::from_value::<ComposeImageHandoffDescriptor>(old_schema).is_err());
    }
}

#[test]
fn acquired_without_instance_has_context_but_no_invented_selection_or_directory() {
    let mut original = descriptor();
    original.payloads[1].selection = None;
    original.payloads[1].acquisition.requested_platform = Some("linux/arm64/v8".into());
    original.payloads[1].configuration = ComposeImageConfiguration::Unobserved {
        reason: ComposeImageConfigurationUnobserved::MultipleConfigurationsWithoutSelectionEvidence,
    };
    original.inventory.services = original.inventory.services[3..].to_vec();
    original.services = vec![
        service(
            "built-without-instance",
            ComposeImageSourceRole::ProviderBacked,
            &[1],
            &[],
        ),
        service("dormant", ComposeImageSourceRole::ImageVolume, &[], &[]),
    ];
    original.validate().unwrap();
    let value = serde_json::to_value(&original).unwrap();
    assert!(value["payloads"][1]["selection"].is_null());
    assert!(
        value["payloads"][1]["acquisition"]
            .get("working_directory")
            .is_none()
    );
    let decoded: ComposeImageHandoffDescriptor = serde_json::from_value(value).unwrap();
    assert_eq!(decoded, original);
    assert!(decoded.payloads[1].selection.is_none());
    assert_eq!(
        decoded.payloads[1]
            .acquisition
            .requested_platform
            .as_deref(),
        Some("linux/arm64/v8")
    );
    assert!(decoded.services[0].instances.is_empty());
}

#[test]
fn selected_observations_must_match_acquisition_without_erasing_empty_context() {
    let mut wrong_id = descriptor();
    wrong_id.payloads[0].acquisition.image_id = format!("sha256:{}", "f".repeat(64));
    assert_eq!(
        wrong_id.validate(),
        Err(ComposeImageHandoffError::ImageObservation)
    );
    let mut wrong_platform = descriptor();
    wrong_platform.payloads[0].acquisition.requested_platform = Some("linux/arm64".into());
    assert_eq!(
        wrong_platform.validate(),
        Err(ComposeImageHandoffError::ImageObservation)
    );
    let original = descriptor();
    // Absent acquisition platform must not validate against a present
    // selection whose explicitly empty argument suppresses ambient defaults.
    let mut absent = original.clone();
    absent.payloads[0].acquisition.requested_platform = None;
    assert_eq!(
        absent.validate(),
        Err(ComposeImageHandoffError::ImageObservation)
    );
    assert_ne!(
        serde_json::to_vec(&absent).unwrap(),
        serde_json::to_vec(&original).unwrap()
    );
    let mut malformed = original;
    malformed.payloads[0].selection = None;
    malformed.payloads[0].acquisition.image_id.clear();
    assert_eq!(
        malformed.validate(),
        Err(ComposeImageHandoffError::ImageObservation)
    );
}

#[test]
fn sealed_inventory_preserves_nonimage_source_roles_and_refuses_crosswired_bindings() {
    let original = descriptor();
    let value = serde_json::to_value(&original).unwrap();
    assert_eq!(
        value["inventory"]["services"][3]["context"]["role"],
        "provider_backed"
    );
    assert_eq!(
        value["inventory"]["services"][4]["context"]["role"],
        "image_volume"
    );
    assert_eq!(
        value["inventory"]["services"][3]["acquired"]
            .as_array()
            .unwrap()
            .len(),
        0
    );
    let mut mismatched_role = original.clone();
    mismatched_role.services[0].source_role = ComposeImageSourceRole::ProviderBacked;
    assert_eq!(
        mismatched_role.validate(),
        Err(ComposeImageHandoffError::Inventory)
    );
    let mut mismatched_source = original.clone();
    mismatched_source.services[0].source_reference = Some("foreign:tag".into());
    assert_eq!(
        mismatched_source.validate(),
        Err(ComposeImageHandoffError::Inventory)
    );
}

#[test]
fn well_shaped_crosswired_image_data_still_requires_the_original_observation_join() {
    let original = descriptor();
    let mut foreign = original.clone();
    foreign.payloads.swap(0, 1);
    // Shape alone cannot authenticate the provider or establish image coverage.
    foreign.validate().unwrap();
    let decoded: ComposeImageHandoffDescriptor =
        serde_json::from_slice(&serde_json::to_vec(&foreign).unwrap()).unwrap();
    assert_ne!(decoded, original);
    assert_ne!(
        decoded.payloads[0].configuration,
        original.payloads[0].configuration
    );
}
