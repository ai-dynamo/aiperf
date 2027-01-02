// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual Oracle producer to report reader, not a fabricated successful outcome.
//! Fake effect execution does not qualify Docker or other real providers.

use super::*;
use crate::execution::task::harbor::{BoundHarborTask, OriginalHarborTask};
use crate::execution::task::source_identity::TaskSourceIdentity;
use crate::runs::trial::LocalProvider;
use crate::runs::trial::fake::{FakeContainerState, FakeScript};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};

// The inline suite drive (program fixture plus the report readers) is a
// deeply nested future whose debug-profile frames outgrow the default
// test-thread stack; the body runs on a worker carrying the same budget the
// suite's own worker threads carry.
#[test]
fn original_executed_program_companions_gate_report_denominator_after_copy() {
    std::thread::Builder::new()
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("build the test runtime")
                .block_on(async {
                    tokio::task::LocalSet::new().run_until(async {
        let source = tempfile::tempdir().unwrap();
        for directory in ["environment", "tests", "steps/one/solution", "steps/two/solution", "steps/two/tests"] {
            std::fs::create_dir_all(source.path().join(directory)).unwrap();
        }
        for (path, content) in [
            ("task.toml", "schema_version='1.0'\nmulti_step_reward_strategy='mean'\nartifacts=['/work/answer.txt']\n[environment]\nworkdir='/work'\nnetwork_mode='no-network'\n[[steps]]\nname='one'\n[[steps]]\nname='two'\n"),
            ("environment/Dockerfile", "FROM fixture\n"),
            ("environment/fake-image.json", r#"{"task":"report-program","workdir":"/work","files":{}}"#),
            ("tests/test.sh", "exit 0\n"),
            ("tests/fake-expect.json", r#"{"/work/answer.txt":"42"}"#),
            ("steps/one/instruction.md", "first"),
            ("steps/two/instruction.md", "second"),
            ("steps/one/solution/solve.sh", "write /work/answer.txt 42\n"),
            ("steps/two/solution/solve.sh", "write /work/marker.txt 43\n"),
            ("steps/two/tests/test.sh", "exit 0\n"),
            ("steps/two/tests/fake-expect.json", r#"{"/work/answer.txt":"42","/work/marker.txt":"43"}"#),
        ] { std::fs::write(source.path().join(path), content).unwrap(); }
        let imported = HarborImporter::new(&NativeSourceAcquirer)
            .import(&HarborSource::local(source.path().to_string_lossy()).unwrap()).unwrap();
        let identity = TaskSourceIdentity::from_package(&imported, "report-program");
        let mut bindings = OriginalHarborTask::materialize(imported).unwrap()
            .bind_step(identity, 0, None).unwrap().into_program_bindings().unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "schema":"aiperf.eval/1", "dataset":{"kind":"instruction", "instruction":"fixture"},
            "agent":{"kind":"native", "preset":"echo"}
        })).unwrap();
        for task in &mut bindings { task.resolve_task_environment(&config, |_| None).unwrap(); }
        let task = BoundHarborTask::from_prepared_bindings(bindings).unwrap();
        let sandbox = serde_json::from_value(serde_json::json!({"verify":"authored", "verifier_egress":"authored"})).unwrap();
        // Record independent expected posture before original execution.
        let expected = crate::runs::trial::eligibility::EligibilityKey::for_tasks(&sandbox, None, None, &[&task]).unwrap();
        let state = FakeContainerState::new(FakeScript::default());
        let run = tempfile::tempdir().unwrap();
        let document = crate::runs::trial::eligibility::eligibility_command(
            &sandbox, expected.clone(), &[task], &run.path().join("eligibility.json"),
            &LocalProvider::Fake(state.clone()), None,
        ).await.unwrap();
        assert_eq!(document.counts.eligible, 1);
        assert_eq!(state.log().iter().filter(|entry| entry.starts_with("verify:")).count(), 2);
        assert_eq!(state.live_containers(), 0);
        let copied = tempfile::tempdir().unwrap();
        crate::runs::trial::eligibility::write_document(&copied.path().join("eligibility.json"), &document).unwrap();
        let mut plan = PlanView::empty_for_test();
        plan.task_ids = vec!["report-program".into()];
        plan.eligibility_key = Some(expected.clone());
        let read = read_eligibility(copied.path(), &plan).unwrap().unwrap();
        assert!(read["report-program"].eligible);
        let reference = document.tasks[0].program.as_ref().unwrap();
        let path = copied.path().join("eligibility-programs").join(format!("{}.jsonl", reference.sha256));
        assert_eq!(std::fs::metadata(&path).unwrap().len(), reference.length);
        // Complete metadata and unchanged independent key cannot hide a missing
        // original selected report/journal stream after an application handoff.
        std::fs::OpenOptions::new().write(true).open(path).unwrap().set_len(reference.length - 1).unwrap();
        assert!(read_eligibility(copied.path(), &plan).is_err());
                    })
                    .await;
                });
        })
        .expect("spawn the test body thread")
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
}
