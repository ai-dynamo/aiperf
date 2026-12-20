// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pure diagnostic privacy controls, not original execution or grade proof.

use super::*;
use crate::model::wire::step::identity::StepKey;
use aiperf_core::model::exchange::redact::SecretValues;

#[test]
fn scoped_failure_diagnostic_masks_original_and_successor_private_values() {
    let initial = PersistenceSecrets::new(SecretValues::new(["initial-private".into()]));
    let successor = PersistenceSecrets::new(SecretValues::new(["later-private".into()]));
    let registry = std::sync::Mutex::new(vec![successor]);
    let reason = redact_reason(
        &initial,
        &registry,
        "freeze initial-private then later-private",
    );
    assert!(!reason.contains("initial-private"));
    assert!(!reason.contains("later-private"));
    let step = StepKey {
        attempt: TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "p".into(),
                task_id: "t".into(),
                repetition_index: 0,
            },
            trial_index: 0,
        },
        plan_digest: "a".repeat(64),
        ordinal: 1,
    };
    let diagnostic = ProgramFailureDiagnostic::Stage {
        step,
        stage: TrialStage::Freeze,
        reason,
    };
    let value = diagnostic.as_value();
    assert_eq!(value["kind"], "stage");
    assert_eq!(value["stage"], "freeze");
    assert_eq!(value["step"]["ordinal"], 1);
    assert!(
        value.get("verification").is_none(),
        "a scoped cause never replaces a verifier"
    );
}

#[test]
fn diagnostic_scope_failure_withholds_text_instead_of_using_empty_redaction() {
    let initial = PersistenceSecrets::new(SecretValues::new(["private-value".into()]));
    let registry = std::sync::Mutex::<Vec<PersistenceSecrets>>::default();
    let _ = std::panic::catch_unwind(|| {
        let _guard = registry.lock().unwrap();
        panic!("fixture registry poison");
    });
    let reason = redact_reason(&initial, &registry, "private-value");
    assert_eq!(
        reason,
        "[diagnostic withheld: persistence provenance unavailable]"
    );
    assert!(!reason.contains("private-value"));
}
