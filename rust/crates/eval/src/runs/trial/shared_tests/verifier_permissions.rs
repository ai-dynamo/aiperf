// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Completed permission failures are utility outcomes, not lost runtime custody.

use super::*;

#[tokio::test(flavor = "current_thread")]
async fn completed_chmod_failure_still_verifies_but_uncertain_transport_does_not() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for mode in [VerifyMode::Fresh, VerifyMode::InPlace] {
                for operation in [
                    FakeOperation::VerifierScriptPermissions,
                    FakeOperation::VerifierScriptPermissionsTransport,
                ] {
                    let task = task(false);
                    let state = FakeContainerState::new(FakeScript {
                        faults: vec![FakeFault {
                            task: "networks".into(),
                            op: operation,
                            times: 1,
                        }],
                        ..Default::default()
                    });
                    let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                    let worker = HarborWorker::open_on(
                        &LocalProvider::Fake(state.clone()),
                        &clock,
                        None,
                    )
                    .unwrap();
                    let services = worker.services(&clock);
                    let record = run_trial(
                        &task,
                        plan(mode),
                        &services,
                        async |dispatcher, _, _, _, _terminal, _runtime| crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                            assert_eq!(
                                write_answer(dispatcher, 1_000_000_000).await,
                                ToolTermination::Exited { code: 0 }
                            );
                            outcome()
                        })),
                    )
                    .await;
                    let log = state.log();
                    if operation == FakeOperation::VerifierScriptPermissions {
                        assert_eq!(record.reward(), Some(1.0), "{:?}", record.verification);
                        assert!(log.iter().any(|entry| entry == "verifier-script-permissions-failed:networks"));
                        assert!(log.iter().any(|entry| entry == "verify:networks"));
                    } else {
                        assert_eq!(record.reward(), None);
                        assert!(!log.iter().any(|entry| entry == "verify:networks"));
                    }
                    worker.close().await;
                    assert_eq!(state.live_containers(), 0);
                }
            }
        })
        .await;
}
