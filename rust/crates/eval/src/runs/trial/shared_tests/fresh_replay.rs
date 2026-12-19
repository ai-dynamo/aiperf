// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual verifier guard closure is independent of descriptive replay data.

use super::*;

#[tokio::test(flavor = "current_thread")]
async fn only_actual_independent_guard_close_sets_retained_fresh_release_witness() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for refused in [false, true] {
                let task = task(false);
                let state = FakeContainerState::new(FakeScript {
                    faults: if refused {
                        vec![FakeFault {
                            task: task.manifest.name.clone(),
                            op: FakeOperation::DeleteRefused,
                            times: 1,
                        }]
                    } else {
                        Vec::new()
                    },
                    ..Default::default()
                });
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let worker =
                    HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None)
                        .unwrap();
                let svc = worker.services(&clock);
                let image = provision_task_image(&task, &svc).await.unwrap();
                let spec = environment_spec(&task, &image.image_id, "none");
                let opened = open_task(&svc, &spec, TaskRole::Verifier, None, None)
                    .await
                    .unwrap();
                let released = std::cell::Cell::new(false);
                let mut record = TrialRecord::failed(TrialStage::Verify, "closure fixture");
                record.verification = VerifyRecord::NotRun {};
                assert_eq!(state.live_containers(), 1);
                assert!(!released.get());
                let mut guard = Some(opened.guard);
                let closed = close_fresh_guard(&mut guard, &mut record, Some(&released)).await;
                assert_eq!(closed, !refused);
                assert_eq!(released.get(), !refused);
                assert_eq!(!record.teardown_errors.is_empty(), refused);
                assert!(matches!(record.verification, VerifyRecord::NotRun {}));
                let absent_release = std::cell::Cell::new(false);
                assert!(close_fresh_guard(&mut None, &mut record, Some(&absent_release)).await);
                assert!(
                    !absent_release.get(),
                    "no guard is not evidence of actual release"
                );
                worker.close().await;
                // An actual refusal leaves actual presence; no synthetic absence
                // or retry is inferred from dropping an observer or a local cell.
                assert_eq!(state.live_containers(), usize::from(refused));
            }
        })
        .await;
}
