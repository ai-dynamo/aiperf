// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native product cancellation controls at the original post-Session boundary.

use crate::capture::run_config::EvalRunConfig;
use aiperf_core::clock::cancellation::RunCancellation;
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::runs::run::run_task;
use aiperf_eval::runs::trial::LocalProvider;
use aiperf_eval::runs::trial::fake::{FakeContainerState, FakeScript};
use serde_json::Value;
use serde_json::json;
use std::{future::Future as _, task::Poll};
use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

/// Execute the real ingress-only preparation APIs before invoking the product.
/// The runtime receives the resulting original dense snapshots unchanged.
pub(super) fn prepare_program(config: &EvalRunConfig, task: BoundHarborTask) -> BoundHarborTask {
    let mut bindings = task.into_program_bindings().unwrap();
    for binding in &mut bindings {
        binding
            .resolve_task_environment(config, |name| std::env::var(name).ok())
            .unwrap();
        binding
            .bind_timeout_multipliers(config.run_or_default().timeout_multipliers)
            .unwrap();
    }
    BoundHarborTask::from_prepared_bindings(bindings).unwrap()
}

#[test]
fn first_program_callback_retains_original_post_agent_execution_on_cancel() {
    run_post_agent_control(false);
}

#[cfg(unix)]
#[test]
fn genuine_freeze_publication_failure_retains_not_run_and_scoped_diagnostic() {
    run_post_agent_control(true);
}

fn run_post_agent_control(is_freeze_failure: bool) {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            tokio::task::LocalSet::new().block_on(&runtime, async {
                tokio::time::timeout(
                    std::time::Duration::from_secs(30),
                    held_post_agent_control(is_freeze_failure),
                )
                .await
                .expect("the original post-Agent execution must settle");
            });
        })
        .unwrap()
        .join()
        .unwrap();
}

async fn held_post_agent_control(is_freeze_failure: bool) {
    let state = FakeContainerState::new(FakeScript::default());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let model_state = state.clone();
    let (gate_sender, gate_receiver) = tokio::sync::oneshot::channel();
    let model = tokio::task::spawn_local(async move {
        let mut gate_sender = Some(gate_sender);
        // Two consecutive submits settle the original native Session. Arming
        // before its final response holds the next actual identity inspection,
        // issued by TaskRuntime::quiesce_agent after that Session returns.
        for index in 0..2 {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut header = Vec::new();
            while !header.ends_with(b"\r\n\r\n") {
                assert!(header.len() < 64 * 1024);
                header.push(stream.read_u8().await.unwrap());
            }
            let header = String::from_utf8(header).unwrap();
            let length = header
                .lines()
                .filter_map(|line| line.split_once(':'))
                .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                .unwrap()
                .1
                .trim()
                .parse::<usize>()
                .unwrap();
            assert!(length < 1024 * 1024);
            let mut body = vec![0; length];
            stream.read_exact(&mut body).await.unwrap();
            if index == 1 {
                gate_sender
                    .take()
                    .unwrap()
                    .send(model_state.hold_next_inspection())
                    .unwrap();
            }
            let call = json!({
                "id": format!("completion-{index}"),
                "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{
                    "index": 0, "id": format!("call-{index}"), "type": "function",
                    "function": {"name": "submit", "arguments": "{}"}
                }]}, "finish_reason": null}]
            });
            let terminal = json!({
                "id": format!("completion-{index}"),
                "object": "chat.completion.chunk", "created": 0, "model": "m",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12}
            });
            let response = format!("data: {call}\n\ndata: {terminal}\n\ndata: [DONE]\n\n");
            let header = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                response.len()
            );
            stream.write_all(header.as_bytes()).await.unwrap();
            stream.write_all(response.as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        }
    });
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("environment")).unwrap();
    std::fs::write(root.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    std::fs::write(
        root.path().join("environment/fake-image.json"),
        br#"{"task":"custody","workdir":"/work","files":{}}"#,
    )
    .unwrap();
    std::fs::write(
        root.path().join("task.toml"),
        "schema_version = \"1.0\"\n[task]\nname = \"example/custody\"\n[environment]\nworkdir = \"/work\"\n[[steps]]\nname = \"one\"\n[[steps]]\nname = \"two\"\n",
    )
    .unwrap();
    for name in ["one", "two"] {
        let step = root.path().join("steps").join(name);
        std::fs::create_dir_all(step.join("tests")).unwrap();
        std::fs::write(step.join("instruction.md"), "Submit the original task.\n").unwrap();
        std::fs::write(step.join("tests/test.sh"), "#!/bin/sh\n").unwrap();
        std::fs::write(step.join("tests/fake-expect.json"), b"{}").unwrap();
    }
    let imported =
        crate::source::import::HarborImporter::new(&crate::source::import::NativeSourceAcquirer)
            .import(
                &crate::source::import::HarborSource::local(root.path().to_string_lossy()).unwrap(),
            )
            .unwrap();
    let task = BoundHarborTask::bind_package_program(&imported, "custody", None).unwrap();
    let configured: EvalRunConfig = serde_json::from_value(json!({
        "schema": "aiperf.eval/1",
        "dataset": {"kind": "harbor", "lock": "/unused/lock.json", "tasks": ["custody"],
                    "max_source_bytes": 1048576, "max_source_entries": 1000},
        "endpoint_profiles": {"m": {"urls": [format!("http://{address}/v1")], "model": "m", "streaming": true}},
        "agent": {"kind": "native", "preset": "aiperf-shell-v1",
                  "limits": {"model_calls": 4, "wall_time_seconds": 60.0},
                  "sampling": {"temperature": 0.0, "max_output_tokens": 128}},
        "sandbox": {"verify": "in_place"},
        "capture": {"raw": true}
    }))
    .unwrap();
    let task = prepare_program(&configured, task);
    let out = tempfile::tempdir().unwrap();
    let output = out.path().join("run");
    let provider = LocalProvider::Fake(state.clone());
    let cancellation = RunCancellation::new();
    let mut execution = Box::pin(run_task(
        &configured,
        &task,
        &output,
        &provider,
        &cancellation,
    ));
    let (entered, release) = tokio::select! {
        result = &mut execution => panic!("run ended before the post-Agent hold: {result:?}"),
        gate = gate_receiver => gate.unwrap(),
    };
    tokio::select! {
        result = &mut execution => panic!("run ended before original inspection: {result:?}"),
        entered = entered => entered.unwrap(),
    }
    model.await.unwrap();
    let trial = output.join("trials/m/custody/rep-0/trial-0");
    let trajectory = trial.join("steps/one/trajectory.jsonl");
    let original_trajectory = std::fs::read(&trajectory).unwrap();
    assert!(String::from_utf8_lossy(&original_trajectory).contains("submitted"));
    assert_eq!(state.live_containers(), 1);
    if !is_freeze_failure {
        cancellation.cancel();
    }
    // Keep the original q held; cancellation must not drop its future.
    assert!(
        std::future::poll_fn(|cx| Poll::Ready(execution.as_mut().poll(cx)))
            .await
            .is_pending()
    );
    assert_eq!(state.live_containers(), 1, "cleanup cannot overtake held q");
    assert!(!trial.join("agent-stage.json").exists());
    assert!(!trial.join("steps/one/agent-stage.json").exists());
    assert!(!trial.join("steps/two").exists());
    if is_freeze_failure {
        // Fail the actual create-new freeze publication after the SAME q settles,
        // without cancellation, synthetic StageFailure or verifier replacement.
        #[cfg(unix)]
        {
            let directory = aiperf_core::fsio::artifact_file::open_directory_no_follow(
                &trial.join("steps/one"),
            )
            .unwrap();
            aiperf_core::fsio::artifact_file::write_create_new_at(
                &directory,
                "agent-stage.json",
                b"occupied-by-fixture\n",
            )
            .unwrap();
        }
    }
    release
        .send(())
        .expect("the SAME original inspection must still be owned");
    let summary = execution.await.unwrap();
    assert_eq!(
        summary.stop,
        Some(aiperf_core::model::agent::stop::AgentStopReason::Submitted)
    );
    assert_eq!(summary.records_written, 2);
    assert_eq!(summary.reward, None);
    assert!(matches!(
        summary.verification,
        Some(crate::model::wire::trial::record::VerifyRecord::NotRun {})
    ));
    assert_eq!(state.live_containers(), 0);
    let log = state.log();
    let released = log
        .iter()
        .position(|entry| entry == "held-inspection:released")
        .unwrap();
    let deleted = log
        .iter()
        .position(|entry| entry == "delete:custody")
        .unwrap();
    assert!(released < deleted, "{log:?}");
    assert_eq!(
        log.iter()
            .filter(|entry| entry.as_str() == "delete:custody")
            .count(),
        1,
        "{log:?}"
    );
    assert!(
        !log.iter().any(|entry| entry == "verify:custody"),
        "{log:?}"
    );
    if is_freeze_failure {
        assert!(!cancellation.is_cancelled());
        assert_eq!(
            std::fs::read(trial.join("steps/one/agent-stage.json")).unwrap(),
            b"occupied-by-fixture\n"
        );
        let document: Value =
            serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
        assert_eq!(document["verification"], json!({"kind":"not_run"}));
        assert_eq!(document["program_failure"]["kind"], "stage");
        assert_eq!(document["program_failure"]["stage"], "freeze");
        assert_eq!(document["program_failure"]["step"]["ordinal"], 0);
        assert!(
            !document["program_failure"]["reason"]
                .as_str()
                .unwrap()
                .is_empty()
        );
        assert!(document["reward"].is_null());
        assert!(!trial.join("steps/two").exists());
        assert!(!trial.join("verify-0").exists());
        assert!(!trial.join("verify-1").exists());
        assert_eq!(std::fs::read(&trajectory).unwrap(), original_trajectory);
        let reference: crate::model::wire::step::result::ProgramAggregateReference =
            serde_json::from_value(document["program_reference"].clone()).unwrap();
        let parent: Value =
            serde_json::from_slice(&std::fs::read(output.join(reference.record.as_str())).unwrap())
                .unwrap();
        assert_eq!(parent["program_failure"], document["program_failure"]);
        assert_eq!(parent["program"]["steps"], json!([]));
        assert_eq!(parent["program"]["settled"], false);
        assert!(parent["program"]["reward"].is_null());
        let journal =
            aiperf_eval::runs::journal::read_journal(&output.join("journal.jsonl")).unwrap();
        assert!(journal.iter().all(|record| !matches!(
            &record.event,
            crate::model::wire::journal::EvalJournalEvent::StepSealed { .. }
                | crate::model::wire::journal::EvalJournalEvent::StepClosed { .. }
        )));
        return;
    }
    assert!(!trial.join("agent-stage.json").exists());
    assert!(!trial.join("steps/one/agent-stage.json").exists());
    assert!(!trial.join("steps/two").exists());
    assert_eq!(std::fs::read(&trajectory).unwrap(), original_trajectory);
    let document: Value =
        serde_json::from_slice(&std::fs::read(trial.join("trial.json")).unwrap()).unwrap();
    assert_eq!(document["verification"], json!({"kind": "not_run"}));
    assert!(document["reward"].is_null());
    assert!(document["steps"].is_null());
    assert_eq!(document["program_interrupted"], true);
    assert!(document.get("completion").is_none());
    assert!(document.get("program_reference").is_none());
    assert!(
        document.get("program_failure").is_none(),
        "ordinary interrupted NotRun does not invent a Freeze error"
    );
    for generation in 0..=2 {
        assert!(
            !trial.join(format!("verify-{generation}")).exists(),
            "observed hard cancellation cannot seal a step or parent report"
        );
    }
    let journal = aiperf_eval::runs::journal::read_journal(&output.join("journal.jsonl")).unwrap();
    assert!(
        journal.iter().all(|record| !matches!(
            record.event,
            crate::model::wire::journal::EvalJournalEvent::StepSealed { .. }
                | crate::model::wire::journal::EvalJournalEvent::StepClosed { .. }
                | crate::model::wire::journal::EvalJournalEvent::TrialFinished { .. }
                | crate::model::wire::journal::EvalJournalEvent::Closed { .. }
        )),
        "no new seal, closure or completed parent is minted after cancellation"
    );
    // Read the actual interrupted writer output, not a hand-authored closure.
    // The true multi-step writer emitted `program_interrupted: true` without a
    // singleton completion marker; the reader must classify it exactly as
    // excluded/cancelled with no parent reward, while the unclosed journal
    // remains the completeness authority.
    let run = aiperf_eval::runs::reporting::reader::read_run_dir(&output).unwrap();
    assert_eq!(
        run.journal_complete,
        Some(false),
        "the unclosed authored-program journal remains the completeness authority"
    );
    let repetition = &run.profiles["m"].tasks[0].repetitions[0];
    assert_eq!(
        repetition.classification,
        crate::model::report::classification::TrialClassification::Excluded {
            reason: crate::model::report::classification::ExclusionReason::Cancelled,
        },
    );
    assert_eq!(repetition.reward, None);
    aiperf_eval::runs::reporting::write_report(&output).unwrap();
    let report: Value =
        serde_json::from_slice(&std::fs::read(output.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["profiles"]["m"]["complete"], false);
    assert_eq!(report["profiles"]["m"]["completion"], "incomplete");
    assert_eq!(report["profiles"]["m"]["excluded"], 1);
    assert_eq!(report["profiles"]["m"]["unscored"], 0);
}
