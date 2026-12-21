// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-byte terminal result shape and disposition controls.

use super::*;
use crate::model::wire::trial::record::{NoRewardCause, PatchApply, StageFailure};
use crate::model::wire::trial::stage::TrialStage;
use std::collections::BTreeMap;

fn original() -> &'static str {
    r#"{"task_id":"storage","repetition_index":0,"trial_index":0,"stop":null,"counters":null,"ledger":null,"trajectory":null,"clock":{"domain":"virtual"},"sandbox":{"verify":"authored","verifier_egress":"authored","verifier_network":"public","egress_assertion":"enforced","agent_network":"public"},"image_id":null,"verification":{"kind":"not_run"},"reward":null,"teardown_errors":[],"leaked_environments":0,"agent_kind":"external","capture":"missing","model_metrics":"absent","artifacts":[],"completion":{"schema":"aiperf.eval.terminal-completion/1","disposition":"completed"}}"#
}
fn fixture() -> TerminalTrialRecord {
    serde_json::from_str(original()).unwrap()
}

#[test]
fn complete_original_wire_roundtrips_without_native_observations_or_inferred_history() {
    let record = fixture();
    record.validate().unwrap();
    assert_eq!(serde_json::to_string(&record).unwrap(), original());
    let mut without_completion = serde_json::to_value(&record).unwrap();
    without_completion
        .as_object_mut()
        .unwrap()
        .remove("completion");
    without_completion.as_object_mut().unwrap().remove("clock");
    let without_completion: TerminalTrialRecord =
        serde_json::from_slice(&serde_json::to_vec(&without_completion).unwrap()).unwrap();
    without_completion.validate().unwrap();
    assert!(without_completion.clock.is_none());
    assert!(without_completion.completion.is_none());
    assert!(without_completion.external_terminal.is_none());
    assert!(without_completion.external_wall_time_ns.is_none());
}

#[test]
fn original_bytes_reject_duplicate_unknown_noncanonical_and_missing_owned_fields() {
    for (old, changed) in [
        (
            "\"task_id\":\"storage\"",
            "\"task_id\":\"storage\",\"task_id\":\"foreign\"",
        ),
        (
            "\"domain\":\"virtual\"",
            "\"domain\":\"virtual\",\"domain\":\"real\"",
        ),
        ("\"domain\":\"virtual\"", "\"domain\":{\"virtual\":null}"),
        ("\"kind\":\"not_run\"", "\"kind\":\"not_run\",\"reward\":1"),
        (
            "\"disposition\":\"completed\"",
            "\"disposition\":\"completed\",\"disposition\":\"interrupted\"",
        ),
        (
            "\"disposition\":\"completed\"",
            "\"disposition\":{\"completed\":null}",
        ),
        ("terminal-completion/1", "terminal-completion/2"),
        ("\"image_id\":null,", ""),
        ("\"reward\":null,", ""),
        ("\"stop\":null,", ""),
        ("\"stop\":null", "\"stop\":{}"),
        (
            "\"agent_kind\":\"external\"",
            "\"provider_setup\":{},\"agent_kind\":\"external\"",
        ),
        (
            "\"image_id\":null",
            "\"selected_verifier_image_id\":null,\"image_id\":null",
        ),
        (
            "\"image_id\":null",
            "\"verification_authority\":{\"declared_artifacts\":null},\"image_id\":null",
        ),
        (
            "\"image_id\":null",
            "\"artifact_transfer\":[{\"status\":\"unavailable\",\"ordinal\":0,\"cause\":{\"host_authority_boundary\":null}}],\"image_id\":null",
        ),
    ] {
        assert!(original().contains(old));
        assert!(
            serde_json::from_str::<TerminalTrialRecord>(&original().replacen(old, changed, 1))
                .is_err(),
            "{changed}"
        );
    }
    let wire = original().replace("\"kind\":\"not_run\"", "\"kind\":\"verified\",\"metrics\":{\"reward\":0,\"\\u0072eward\":1},\"exit_status\":0,\"apply\":\"artifacts\",\"reward_digest\":\"original\",\"is_reward_json\":true");
    assert!(serde_json::from_str::<TerminalTrialRecord>(&wire).is_err());
}

#[test]
fn original_disposition_preserves_zero_no_reward_failure_and_interruption_meanings() {
    for verification in [
        VerifyRecord::Verified {
            metrics: BTreeMap::from([("reward".into(), 0.0)]),
            exit_status: 0,
            apply: PatchApply::Artifacts,
            reward_digest: "original".into(),
            is_reward_json: true,
        },
        VerifyRecord::PatchApplyFailed {},
        VerifyRecord::PatchTooLarge { bytes: 4_194_305 },
        VerifyRecord::NoReward {
            cause: NoRewardCause::RewardAbsent,
            exit_status: Some(0),
        },
        VerifyRecord::NotRun {},
        VerifyRecord::Failed(StageFailure {
            stage: TrialStage::Verify,
            reason: "original failure".into(),
            admission: None,
        }),
    ] {
        let mut record = fixture();
        let disposition = TerminalCommandDisposition::from_original(false, &verification);
        record.reward = verification.reward();
        record.verification = verification;
        record.completion = Some(TerminalCompletionRecord::new(disposition));
        record.validate().unwrap();
        assert_eq!(
            disposition == TerminalCommandDisposition::InfrastructureFailed,
            matches!(record.verification, VerifyRecord::Failed(_))
        );
        record.completion = Some(TerminalCompletionRecord::new(
            TerminalCommandDisposition::Interrupted,
        ));
        assert_eq!(
            record.validate().is_ok(),
            matches!(record.verification, VerifyRecord::NotRun {})
        );
        assert_eq!(
            TerminalCommandDisposition::from_original(true, &record.verification),
            TerminalCommandDisposition::Interrupted
        );
    }
    let mut inconsistent = fixture();
    inconsistent.reward = Some(0.0);
    assert!(inconsistent.validate().is_err());
    inconsistent.reward = Some(f64::NAN);
    assert!(inconsistent.validate().is_err());
}

#[test]
fn original_clock_retains_virtual_epochs_and_existing_core_anchor_semantics() {
    let mut record = fixture();
    record.clock = Some(TrialClock {
        domain: TrialClockDomain::Virtual,
        utc_anchor: Some(aiperf_core::clock::UtcMonotonicAnchor::new(0, -7, 1_000_001).unwrap()),
    });
    record.validate().unwrap();
    let roundtrip: TerminalTrialRecord =
        serde_json::from_slice(&serde_json::to_vec(&record).unwrap()).unwrap();
    assert_eq!(roundtrip.clock, record.clock);
    record
        .clock
        .as_mut()
        .unwrap()
        .utc_anchor
        .as_mut()
        .unwrap()
        .utc_ns = -1;
    assert!(record.validate().is_err());
}

#[test]
fn annotations_preserve_unavailable_provenance_without_backfill() {
    let mut record = fixture();
    let unavailable = r#"{"source":"/authored/☃","status":"failed","destination":"artifacts/old","manifest":"unavailable","cause":"declaration_provenance_unavailable","trust":"untrusted"}"#;
    let annotation: TerminalArtifactRecord = serde_json::from_str(unavailable).unwrap();
    assert_eq!(serde_json::to_string(&annotation).unwrap(), unavailable);
    record.artifacts.push(annotation);
    record.validate().unwrap();
    let normal = r#"{"source":"/authored/☃","destination":"artifacts/answer","type":"file","status":"ok","service":null,"exclude":[],"trust":"untrusted","inventory":"artifact-inventory/000000.json"}"#;
    let mut annotation: TerminalArtifactRecord = serde_json::from_str(normal).unwrap();
    record.artifacts = vec![annotation.clone()];
    record.validate().unwrap();
    if let TerminalArtifactRecord::Captured(entry) = &mut annotation {
        entry.inventory = Some("artifact-inventory/000001.json".into());
    }
    record.artifacts = vec![annotation];
    assert!(record.validate().is_err());
    assert!(
        serde_json::from_str::<TerminalArtifactRecord>(&normal.replace("\"service\":null,", ""))
            .is_err()
    );
    assert!(
        serde_json::from_str::<TerminalArtifactRecord>(
            &normal.replace("\"source\":", "\"source\":\"duplicate\",\"source\":")
        )
        .is_err()
    );
}
