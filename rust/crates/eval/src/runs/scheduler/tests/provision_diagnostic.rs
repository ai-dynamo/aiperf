// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end proof for the task-private provisioning diagnostic: a failed
//! task-image build keeps its bounded provider detail in the trial-private
//! `provision-diagnostic.txt` artifact while the verification record carries
//! only the fixed content-free reason and the leaf-name link. The fake
//! provider's fault message is fixed text; the credential-redaction proof for
//! the diagnostic content lives at the eval-docker pump/classifier seam.

use super::*;

fn verification_json(run_dir: &Path, trial: u32, generation: u32) -> (PathBuf, serde_json::Value) {
    let path = run_dir
        .join("trials/p/a/rep-0")
        .join(format!("trial-{trial}"))
        .join(format!("verify-{generation}"))
        .join("verification.json");
    let bytes = std::fs::read(&path).expect("verification record exists");
    (
        path,
        serde_json::from_slice(&bytes).expect("verification record parses"),
    )
}

fn provision_diagnostic_path(run_dir: &Path, trial: u32, generation: u32) -> PathBuf {
    run_dir
        .join("trials/p/a/rep-0")
        .join(format!("trial-{trial}"))
        .join(format!("verify-{generation}"))
        .join(crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE)
}

#[tokio::test]
async fn failed_task_image_build_persists_a_task_private_provision_diagnostic() {
    let fixture = Fixture::new(config(
        &["a"],
        &["p"],
        serde_json::json!({ "concurrency": { "trials": 1 } }),
    ));
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run_dir = fixture.run_dir("build-failure-diagnostic");
    let state = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".to_owned(),
            op: FakeOperation::ImageBuild,
            times: 1,
        }],
        ..FakeScript::default()
    });
    let outcome = local(run_eval_run(
        &run_dir,
        plan,
        tasks,
        services(
            &state,
            &sessions(&[("a", GOLD)]),
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .unwrap();
    // A provision-stage build failure is an infrastructure terminal for THAT
    // trial — never a score and never an agent execution — and earns a
    // whole-trial retry while the trial's budget lasts: the once
    // failing build succeeds on the retry, so the trial ends scored.
    assert!(outcome.complete);
    assert_eq!(outcome.counts.infrastructure_failed, 0);
    assert_eq!(outcome.counts.scored, 1);
    assert_eq!(results(&run_dir)[0]["reward"], 1.0);

    // Trial 0's record proves its agent never ran; the retry's did.
    let trial_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(run_dir.join("trials/p/a/rep-0/trial-0/trial.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(trial_json["agent"], serde_json::Value::Null);
    let retry_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(run_dir.join("trials/p/a/rep-0/trial-1/trial.json")).unwrap(),
    )
    .unwrap();
    assert!(retry_json["agent"].is_object());

    // The failed trial's verification record carries the fixed content-free
    // reason and the fixed leaf-name link — never the provider's diagnostic
    // text.
    let (_path, verification) = verification_json(&run_dir, 0, 0);
    assert_eq!(verification["verification"]["kind"], "failed");
    assert_eq!(verification["verification"]["stage"], "provision");
    assert_eq!(
        verification["verification"]["reason"],
        "trial failed: Docker task environment build failed"
    );
    assert_eq!(
        verification["classification"]["kind"],
        "infrastructure_failed"
    );
    assert_eq!(verification["classification"]["cause"], "environment_open");
    assert_eq!(verification["reward"], serde_json::Value::Null);
    assert_eq!(
        verification["provision_diagnostic"],
        crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE
    );
    assert!(
        !serde_json::to_string(&verification)
            .unwrap()
            .contains("injected image build failure"),
        "the provider's diagnostic text never enters the record"
    );

    // The trial-private artifact holds the bounded redacted provider detail
    // (the documented 4096-byte public diagnostic cap, marker included).
    let diagnostic = std::fs::read_to_string(provision_diagnostic_path(&run_dir, 0, 0)).unwrap();
    assert_eq!(
        diagnostic,
        "fake provider fault: injected image build failure"
    );
    assert!(diagnostic.len() <= 4096);

    // The retry attempt rebuilt successfully and carries no diagnostic.
    let (_path, retry_verification) = verification_json(&run_dir, 1, 0);
    assert_eq!(retry_verification["reward"], 1.0);
    assert!(retry_verification.get("provision_diagnostic").is_none());
    assert!(!provision_diagnostic_path(&run_dir, 1, 0).exists());
}

#[tokio::test]
async fn regrade_reprovision_failure_links_the_diagnostic_and_preserves_the_original_record() {
    let fixture = Fixture::new(config(
        &["a"],
        &["p"],
        serde_json::json!({ "concurrency": { "trials": 1 } }),
    ));
    let run_dir = fixture.run_dir("regrade-reprovision-failure");
    let sessions = sessions(&[("a", GOLD)]);
    local(run_eval_run(
        &run_dir,
        fixture.plan(&fixture.tasks()),
        fixture.tasks(),
        services(
            &FakeContainerState::new(FakeScript::default()),
            &sessions,
            EvalRunHooks::default(),
            policy(),
        ),
    ))
    .await
    .unwrap();
    let (verify_zero_path, verify_zero) = verification_json(&run_dir, 0, 0);
    assert_eq!(verify_zero["reward"], 1.0);
    assert!(verify_zero.get("provision_diagnostic").is_none());
    let verify_zero_bytes = std::fs::read(&verify_zero_path).unwrap();
    assert!(!provision_diagnostic_path(&run_dir, 0, 0).exists());

    // The regrade re-provisions the build-image task to prove the pinned
    // identity; the injected build failure must record a failed verify
    // generation with the diagnostic link, leaving generation 0 untouched.
    let faulted = FakeContainerState::new(FakeScript {
        faults: vec![FakeFault {
            task: "a".to_owned(),
            op: FakeOperation::ImageBuild,
            times: 1,
        }],
        ..FakeScript::default()
    });
    let regraded = local(regrade_eval_run(
        &RunDirLock::acquire(&run_dir).unwrap(),
        fixture.tasks(),
        services(&faulted, &sessions, EvalRunHooks::default(), policy()),
    ))
    .await
    .unwrap();
    assert_eq!(regraded.generation, 1);

    let (_path, verify_one) = verification_json(&run_dir, 0, 1);
    assert_eq!(verify_one["verification"]["kind"], "failed");
    assert_eq!(verify_one["verification"]["stage"], "verify");
    assert_eq!(
        verify_one["verification"]["reason"],
        "trial failed: Docker task environment build failed"
    );
    assert_eq!(verify_one["reward"], serde_json::Value::Null);
    assert_eq!(
        verify_one["provision_diagnostic"],
        crate::runs::trial::provision_diagnostic::PROVISION_DIAGNOSTIC_FILE
    );
    let diagnostic = std::fs::read_to_string(provision_diagnostic_path(&run_dir, 0, 1)).unwrap();
    assert_eq!(
        diagnostic,
        "fake provider fault: injected image build failure"
    );

    // The original execution's generation-0 record is byte-identical (the
    // failed regrade's exclusion semantics for current results are the regrade
    // contract's own affair, not asserted here).
    assert_eq!(std::fs::read(&verify_zero_path).unwrap(), verify_zero_bytes);
}
