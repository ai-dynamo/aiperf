// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Retained binding descriptions and real file custody, not daemon, execution or grading proof.

use super::*;
use crate::capture::run_config::SandboxConfig;
use crate::execution::task::harbor::BoundHarborTask;

#[test]
fn canonical_cohort_is_shared_and_verified_before_decoding_or_reusing_rows() {
    let task = BoundHarborTask::from_prepared_bindings(
        crate::runs::trial::eligibility::tests::prepared_program_bindings(2),
    )
    .unwrap();
    let sandbox: SandboxConfig =
        serde_json::from_value(serde_json::json!({"verify":"authored", "verifier_egress":"none"}))
            .unwrap();
    let key = EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
    let plans = crate::runs::trial::eligibility::reference_attempt_plans(
        &sandbox,
        &key,
        &task,
        &key.task_timing.as_ref().unwrap()[0],
    )
    .unwrap();
    let inputs = [EligibilityInput {
        task: &task,
        plans,
        is_uv_unproven: false,
    }];
    let root = tempfile::tempdir().unwrap();
    let held = aiperf_core::fsio::artifact_file::open_directory_no_follow(root.path()).unwrap();
    let mut files = ProgramEvidenceFiles::default();
    let reference = publish(&held, &inputs, &key, &mut files).unwrap().unwrap();
    let mut seen = 0;
    read_programs(&files, &reference, &key, |selection, rows| {
        assert_eq!(selection, 0);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].step_ordinal, 0);
        assert_eq!(rows[1].step_ordinal, 1);
        assert_eq!(
            rows[0].timing.agent_allowance.unwrap().duration().as_secs(),
            2
        );
        assert_eq!(
            rows[1].timing.agent_allowance.unwrap().duration().as_secs(),
            3
        );
        seen += 1;
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, 1);
    let source = std::fs::read_dir(root.path())
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    let before = std::fs::read(source.path()).unwrap();
    let mut changed = before.clone();
    changed[0] = b'[';
    std::fs::write(source.path(), &changed).unwrap();
    // A new self-consistent byte reference cannot authorize a foreign input
    // stream: the expected canonical binding comes from the independent key.
    let forged = files
        .retain(&held, source.file_name().to_str().unwrap())
        .unwrap();
    assert_ne!(forged.sha256, reference.sha256);
    assert!(
        read_programs(&files, &forged, &key, |_, _| panic!(
            "foreign source must refuse before decoding/consumption"
        ))
        .is_err()
    );
    assert_eq!(std::fs::read(source.path()).unwrap(), changed);
    std::fs::write(source.path(), &before).unwrap();
    verify(&files, &reference, &key).unwrap();
    for field in ["harbor_sha256", "selection_sha256"] {
        let mut rows = serde_json::Deserializer::from_slice(&before)
            .into_iter::<ReferenceProgramStepBinding>()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        match field {
            "harbor_sha256" => rows[1].harbor_sha256 = "1".repeat(64),
            "selection_sha256" => rows[1].selection_sha256 = "2".repeat(64),
            _ => panic!("unexpected test case"),
        }
        let mut bytes = Vec::new();
        let mut binding = ReferenceProgramBindingHasher::default();
        for row in rows {
            row.write_canonical(&mut bytes).unwrap();
            binding.push(&row).unwrap();
        }
        let mut forged_key = key.clone();
        forged_key.program_timing = binding.finish(1, None);
        std::fs::write(source.path(), &bytes).unwrap();
        let forged = files
            .retain(&held, source.file_name().to_str().unwrap())
            .unwrap();
        let error = read_programs(&files, &forged, &forged_key, |_, _| {
            panic!("inconsistent original member receipts must not be consumed")
        })
        .unwrap_err();
        assert!(
            error.to_string().contains("lineage differs"),
            "{field}: {error}"
        );
    }
}

#[test]
fn missing_original_file_lease_never_becomes_a_pathname_lookup() {
    let sandbox: SandboxConfig =
        serde_json::from_value(serde_json::json!({"verify":"authored", "verifier_egress":"none"}))
            .unwrap();
    let key = EligibilityKey::for_tasks(
        &sandbox,
        None,
        None,
        &[&BoundHarborTask::from_prepared_bindings(
            crate::runs::trial::eligibility::tests::prepared_program_bindings(2),
        )
        .unwrap()],
    )
    .unwrap();
    let reference = ProgramEvidenceReference {
        sha256: "a".repeat(64),
        length: 1,
    };
    assert!(verify(&ProgramEvidenceFiles::default(), &reference, &key).is_err());
}
