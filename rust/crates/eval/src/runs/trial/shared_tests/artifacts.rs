// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Fake lifecycle wiring proofs; these do not establish real Docker/tar parity.

use super::*;
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use std::io::Read;

fn native_task() -> BoundHarborTask {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("environment")).unwrap();
    std::fs::create_dir(root.path().join("tests")).unwrap();
    std::fs::write(root.path().join("task.toml"), "[environment]\nworkdir = '/testbed'\n[[artifacts]]\nsource = '/work/native.bin'\ndestination = 'chosen/binary.bin'\n[[artifacts]]\nsource = '/work/missing.bin'\ndestination = 'missing.bin'\n").unwrap();
    std::fs::write(
        root.path().join("instruction.md"),
        "Write the declared binary artifact.",
    )
    .unwrap();
    std::fs::write(root.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    std::fs::write(
        root.path().join("environment/fake-image.json"),
        br#"{"task":"native-artifacts","files":{}}"#,
    )
    .unwrap();
    std::fs::write(root.path().join("tests/fake-expect.json"), b"{}").unwrap();
    std::fs::write(root.path().join("tests/test.sh"), b"exit 0\n").unwrap();
    let source = HarborSource::local(root.path().to_string_lossy().into_owned()).unwrap();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&source)
        .unwrap();
    let mut task = BoundHarborTask::bind_package(&imported, "native-artifacts", None).unwrap();
    task.manifest.agent_network = PhaseNetwork::NoNetwork;
    task.manifest.verifier_network = PhaseNetwork::NoNetwork;
    task
}
async fn write_binary(dispatcher: Rc<dyn ToolDispatcher>) {
    // Expected bytes below are independent of the hex producer and tar builder.
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new("native-binary").unwrap(),
        name: "bash".into(),
        args: bytes::Bytes::from_static(
            br#"{"command":"write-hex /work/native.bin 00ff80410d0a"}"#,
        ),
    };
    let stop = CancelLatch::new();
    let result = dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                stop: &stop,
                timeout_ns: Some(1_000_000_000),
                planned_seq: None,
            },
        )
        .await;
    assert_eq!(result.termination, ToolTermination::Exited { code: 0 });
}

#[tokio::test(flavor = "current_thread")]
async fn native_declared_binary_reaches_actual_record_shared_writers_and_restart_reader() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = native_task();
            assert!(matches!(
                task.inputs.endpoint(),
                AgentEndpoint::RequestPlane
            ));
            assert!(task.inputs.provider_environment().is_empty());
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let services = worker.services(&clock);
            let record = run_trial(
                &task,
                plan(VerifyMode::Fresh),
                &services,
                async |dispatcher, _, _, _, _terminal, _runtime| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        write_binary(dispatcher).await;
                        outcome()
                    }))
                },
            )
            .await;
            let captured = record
                .artifacts
                .iter()
                .find(|artifact| artifact.declaration.source() == "/work/native.bin")
                .unwrap();
            let ArtifactOutcome::Collected { payload } = &captured.outcome else {
                panic!("native artifact was not collected: {:?}", captured.outcome);
            };
            let mut raw = Vec::new();
            payload
                .member_reader(0)
                .unwrap()
                .read_to_end(&mut raw)
                .unwrap();
            assert_eq!(raw, b"\0\xff\x80A\r\n");
            assert!(
                record
                    .artifacts
                    .iter()
                    .any(
                        |artifact| artifact.declaration.source() == "/work/missing.bin"
                            && matches!(artifact.outcome, ArtifactOutcome::Unavailable)
                    )
            );
            assert!(
                state
                    .log()
                    .iter()
                    .any(|event| event == "artifact:native-artifacts:/work/native.bin")
            );
            let trial = tempfile::tempdir().unwrap();
            let seal = persist_raw_artifacts(trial.path(), &record.artifacts).unwrap();
            let fields =
                write_harbor_trial_artifacts(trial.path(), &record, HarborArtifactLayout::Trial)
                    .unwrap();
            assert!(
                fields
                    .iter()
                    .any(|entry| entry["source"] == "/work/native.bin" && entry["status"] == "ok")
            );
            assert_eq!(
                std::fs::read(trial.path().join("artifacts/chosen/binary.bin")).unwrap(),
                b"\0\xff\x80A\r\n"
            );
            // Both application drivers, including the external driver, use the
            // shared write_harbor_trial_artifacts primitive.
            let second = tempfile::tempdir().unwrap();
            let direct = write_declared_artifacts(second.path(), &record.artifacts).unwrap();
            assert_eq!(fields, direct);
            assert_eq!(
                std::fs::read(second.path().join("artifacts/chosen/binary.bin")).unwrap(),
                b"\0\xff\x80A\r\n"
            );
            drop(record);
            let restored = reload_raw_artifacts(trial.path(), &seal).unwrap();
            let captured = restored
                .iter()
                .find(|artifact| artifact.declaration.source() == "/work/native.bin")
                .unwrap();
            let ArtifactOutcome::Collected { payload } = &captured.outcome else {
                panic!("unexpected test case");
            };
            let mut raw = Vec::new();
            payload
                .member_reader(0)
                .unwrap()
                .read_to_end(&mut raw)
                .unwrap();
            assert_eq!(raw, b"\0\xff\x80A\r\n");
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn native_cancel_after_binary_write_does_not_invent_a_successful_capture() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let task = native_task();
            let state = FakeContainerState::new(FakeScript::default());
            let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
            let worker =
                HarborWorker::open_on(&LocalProvider::Fake(state.clone()), &clock, None).unwrap();
            let services = worker.services(&clock);
            let cancellation = CancelLatch::new();
            let stage = run_agent_stage(
                &task,
                plan(VerifyMode::Fresh),
                &services,
                None,
                Some(&cancellation),
                None,
                &mut (),
                async |dispatcher, _, _, _, _terminal, _runtime, _state| {
                    crate::runs::trial::AgentPhaseOutcome::Session(Box::new({
                        write_binary(dispatcher).await;
                        cancellation.fire(CancelSource::Operator);
                        outcome()
                    }))
                },
                async |_, _| Ok(()),
                StepVerificationSelection::Enabled,
            )
            .await;
            let AgentStage::Terminal(record) = stage else {
                panic!("cancelled Agent cannot freeze");
            };
            assert!(record.artifacts.is_empty());
            assert!(matches!(record.verification, VerifyRecord::NotRun {}));
            assert!(
                !state
                    .log()
                    .iter()
                    .any(|event| event.starts_with("artifact:"))
            );
            worker.close().await;
            assert_eq!(state.live_containers(), 0);
        })
        .await;
}
