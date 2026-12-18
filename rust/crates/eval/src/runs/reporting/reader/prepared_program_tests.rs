// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Report admission joins original graded observations to independent prepared pins.

use crate::runs::prepared_oracle_program as prepared;

use super::*;

#[tokio::test(flavor = "current_thread")]
async fn original_prepared_create_failure_remains_readable_without_invented_pins() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let fixture = prepared::prepared(false).await;
            fixture
                .state
                .arm_fault(crate::runs::trial::fake::FakeFault {
                    task: "prepared-oracle".into(),
                    op: crate::runs::trial::fake::FakeOperation::Create,
                    times: 1,
                });
            let sandbox = serde_json::from_value(
                serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
            )
            .unwrap();
            let key = crate::runs::trial::eligibility::EligibilityKey::for_tasks(
                &sandbox,
                None,
                None,
                &[&fixture.task],
            )
            .unwrap();
            let output = tempfile::tempdir().unwrap();
            let document = crate::runs::trial::eligibility::eligibility_command(
                &sandbox,
                key.clone(),
                &[fixture.task],
                &output.path().join("eligibility.json"),
                &fixture.provider,
                None,
            )
            .await
            .unwrap();
            assert_eq!(document.counts.infrastructure_failed, 1);
            // A prepared image is an input pin, not an observed environment:
            // the failed create must not promote it into the trial's facts.
            assert!(document.tasks[0].image_id.is_none());
            assert!(
                fixture
                    .state
                    .log()
                    .iter()
                    .all(|line| !line.starts_with("verify:"))
            );
            assert_eq!(fixture.state.live_containers(), 0);
            let mut plan = PlanView::empty_for_test();
            plan.task_ids = vec!["prepared-oracle".into()];
            plan.eligibility_key = Some(key);
            let reading = read_eligibility(output.path(), &plan).unwrap().unwrap();
            assert!(!reading["prepared-oracle"].eligible);
            assert_eq!(
                reading["prepared-oracle"].reason.as_deref(),
                Some("infrastructure_failed")
            );
        })
        .await;
}

// The inline suite drive (the prepared-program fixture plus the report
// readers) is a deeply nested future whose debug-profile frames outgrow the
// default test-thread stack; the body runs on a worker carrying the same
// budget the suite's own worker threads carry.
#[test]
fn original_prepared_grades_cannot_omit_binding_facts_in_report_companions() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build the test runtime")
                .block_on(async {
                    tokio::task::LocalSet::new()
                        .run_until(async {
                            for separate in [false, true] {
                                let fixture = prepared::prepared(separate).await;
                                let sandbox = serde_json::from_value(
                    serde_json::json!({"verify":"authored", "verifier_egress":"authored"}),
                )
                .unwrap();
                                let key =
                                    crate::runs::trial::eligibility::EligibilityKey::for_tasks(
                                        &sandbox,
                                        None,
                                        None,
                                        &[&fixture.task],
                                    )
                                    .unwrap();
                                let output = tempfile::tempdir().unwrap();
                                let document =
                                    crate::runs::trial::eligibility::eligibility_command(
                                        &sandbox,
                                        key.clone(),
                                        &[fixture.task],
                                        &output.path().join("eligibility.json"),
                                        &fixture.provider,
                                        None,
                                    )
                                    .await
                                    .unwrap();
                                assert_eq!(document.counts.eligible, 1);
                                assert_eq!(
                                    fixture
                                        .state
                                        .log()
                                        .iter()
                                        .filter(|line| line.starts_with("verify:"))
                                        .count(),
                                    2
                                );
                                assert_eq!(fixture.state.live_containers(), 0);
                                let mut plan = PlanView::empty_for_test();
                                plan.task_ids = vec!["prepared-oracle".into()];
                                plan.eligibility_key = Some(key);
                                for field in [
                                    "image_id",
                                    "image_emulation",
                                    "effective_workdir",
                                    "selected_verifier_image_id",
                                ] {
                                    if field == "selected_verifier_image_id" && !separate {
                                        continue;
                                    }
                                    let copied = tempfile::tempdir().unwrap();
                                    crate::runs::trial::eligibility::write_document(
                                        &copied.path().join("eligibility.json"),
                                        &document,
                                    )
                                    .unwrap();
                                    let original =
                                        read_eligibility(copied.path(), &plan).unwrap().unwrap();
                                    assert!(original["prepared-oracle"].eligible);
                                    prepared::omit_observation(copied.path(), field);
                                    let error = read_eligibility(copied.path(), &plan).unwrap_err();
                                    match error {
                                        ReportError::Corrupt { reason, .. } => {
                                            assert!(
                                reason.contains(
                                    "original program evidence is unavailable or mismatched"
                                ),
                                "{field}: {reason}"
                            );
                                            assert!(!reason.contains("differs or is missing"));
                                        }
                                        error => {
                                            panic!("{field}: unexpected public error: {error}")
                                        }
                                    }
                                }
                            }
                        })
                        .await;
                });
        })
        .expect("spawn the test body thread")
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
}
