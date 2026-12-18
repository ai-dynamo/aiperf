// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Passive binding descriptions only; no prepared handles, execution or eligibility are fabricated.

use super::*;
use sha2::Digest as _;

fn row() -> ReferenceProgramStepBinding {
    ReferenceProgramStepBinding {
        selection_index: 2,
        step_ordinal: 0,
        timing: ReferenceTaskTiming {
            name: "member".into(),
            ordinal: 17,
            agent_allowance: Some(std::time::Duration::from_secs(3).into()),
            verifier_allowance: std::time::Duration::from_secs(5).into(),
        },
        source_digest: ArtifactDigest::from_bytes(b"original source"),
        normalized_package_digest: ArtifactDigest::from_bytes(b"original normalized package"),
        harbor_sha256: "1".repeat(64),
        selection_sha256: "2".repeat(64),
        plan_sha256: "a".repeat(64),
        name: "original step".into(),
        strategy: "mean".into(),
        min_reward: Some(BTreeMap::new()),
        verifier_mode: VerifierMode::Shared,
        workdir: Some("/work".into()),
        user: None,
        verifier_user: None,
        agent_network: "public".into(),
        verifier_network: "public".into(),
        image: ReferenceImageBinding::Build {},
        verifier: None,
    }
}

fn digest(rows: &[ReferenceProgramStepBinding]) -> ReferenceProgramTimingBinding {
    let mut digest = ReferenceProgramBindingHasher::default();
    for row in rows {
        digest.push(row).unwrap();
    }
    digest.finish(1, None).unwrap()
}

#[test]
fn provenance_and_original_order_are_bound_independently_of_timing() {
    let first = row();
    let original = digest(std::slice::from_ref(&first));
    for mutation in [
        "selection",
        "ordinal",
        "source",
        "normalized",
        "harbor",
        "selection_receipt",
        "plan",
        "name",
        "gate",
        "strategy",
        "mode",
        "workdir",
        "network",
        "image",
    ] {
        let mut changed = first.clone();
        match mutation {
            "selection" => changed.selection_index += 1,
            "ordinal" => changed.step_ordinal += 1,
            "source" => changed.source_digest = ArtifactDigest::from_bytes(b"foreign source"),
            "normalized" => {
                changed.normalized_package_digest = ArtifactDigest::from_bytes(b"foreign package")
            }
            "harbor" => changed.harbor_sha256 = "3".repeat(64),
            "selection_receipt" => changed.selection_sha256 = "4".repeat(64),
            "plan" => changed.plan_sha256 = "b".repeat(64),
            "name" => changed.name = "foreign name".into(),
            "gate" => changed.min_reward = None,
            "strategy" => changed.strategy = "final".into(),
            "mode" => changed.verifier_mode = VerifierMode::Separate,
            "workdir" => changed.workdir = Some("/other".into()),
            "network" => changed.verifier_network = "no-network".into(),
            "image" => {
                changed.image = ReferenceImageBinding::Prepared {
                    image_id: format!("sha256:{}", "c".repeat(64)),
                    entry_sha256: "d".repeat(64),
                    uv_is_proven: false,
                    emulation: None,
                }
            }
            _ => panic!("unexpected test case"),
        }
        assert_eq!(first.timing, changed.timing);
        assert_ne!(
            original,
            digest(std::slice::from_ref(&changed)),
            "{mutation}"
        );
    }
    let mut second = first.clone();
    second.step_ordinal = 1;
    assert_ne!(
        digest(&[first.clone(), second.clone()]),
        digest(&[second, first])
    );
}

#[test]
fn standalone_receipt_absence_is_explicit_not_a_missing_source_field() {
    let mut original = row();
    original.harbor_sha256.clear();
    original.selection_sha256.clear();
    let value = serde_json::to_value(&original).unwrap();
    assert_eq!(value["harbor_sha256"], "");
    assert_eq!(value["selection_sha256"], "");
    assert_eq!(
        serde_json::from_value::<ReferenceProgramStepBinding>(value.clone()).unwrap(),
        original
    );
    for field in ["harbor_sha256", "selection_sha256"] {
        let mut missing = value.clone();
        missing.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<ReferenceProgramStepBinding>(missing).is_err());
    }
}

#[test]
fn canonical_encoded_bytes_bind_identically_before_any_row_decode() {
    let original = row();
    let expected = digest(std::slice::from_ref(&original));
    let mut bytes = serde_json::to_vec(&original).unwrap();
    bytes.push(b'\n');
    let mut encoded = ReferenceProgramBindingHasher::default();
    for chunk in bytes.chunks(17) {
        encoded.update_encoded(chunk).unwrap();
    }
    assert_eq!(encoded.finish(1, None).unwrap(), expected);
    assert_eq!(expected.encoded_length, bytes.len() as u64);
    assert_eq!(
        expected.encoded_sha256,
        format!("{:x}", Sha256::digest(&bytes))
    );
    let mut foreign = ReferenceProgramBindingHasher::default();
    foreign.update_encoded(&bytes).unwrap();
    foreign.update_encoded(b" ").unwrap();
    assert_ne!(foreign.finish(1, None).unwrap(), expected);
}

#[test]
fn encoded_length_overflow_refuses_before_changing_either_digest() {
    // Counter-only control, not a fabricated huge file or input authority.
    let mut writer = ReferenceProgramBindingHasher {
        encoded_length: u64::MAX,
        ..Default::default()
    };
    let separated = writer.separated.clone().finalize();
    let encoded = writer.encoded.clone().finalize();
    assert!(writer.update_encoded(b"x").is_err());
    assert_eq!(writer.encoded_length, u64::MAX);
    assert_eq!(writer.separated.finalize(), separated);
    assert_eq!(writer.encoded.finalize(), encoded);
}

#[test]
fn passive_bindings_are_strict_and_do_not_encode_live_or_private_authority() {
    let original = row();
    let mut value = serde_json::to_value(&original).unwrap();
    assert_eq!(
        serde_json::from_value::<ReferenceProgramStepBinding>(value.clone()).unwrap(),
        original
    );
    assert_eq!(value["image"], serde_json::json!({"kind": "build"}));
    let mut foreign_image = value.clone();
    foreign_image["image"]["runtime"] = serde_json::json!("not authority");
    assert!(serde_json::from_value::<ReferenceProgramStepBinding>(foreign_image).is_err());
    value["runtime"] = serde_json::json!("not authority");
    assert!(serde_json::from_value::<ReferenceProgramStepBinding>(value).is_err());
    let mut invalid = original;
    invalid.min_reward = Some(BTreeMap::from([("reward".into(), f64::INFINITY)]));
    assert!(
        ReferenceProgramBindingHasher::default()
            .push(&invalid)
            .is_err()
    );
    assert!(
        ReferenceProgramBindingHasher::default()
            .finish(0, None)
            .is_none()
    );
}
