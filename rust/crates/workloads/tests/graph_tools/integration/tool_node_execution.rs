// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::cell::RefCell;
#[cfg(unix)]
use std::rc::Rc;

use aiperf_core::clock::RealClock;
#[cfg(unix)]
use aiperf_core::clock::SimClock;
#[cfg(unix)]
use aiperf_workloads::graph::tools::{EnvironmentToolDispatcher, GuardedToolCommandPolicy};
use aiperf_workloads::graph::tools::{LocalSessionSandbox, ToolSandbox, WorkspaceSpec};

use aiperf_core::model::graph::model::{ToolExecutionSemantics, ToolNode};
use aiperf_workloads::graph::tools::test_support::InMemoryToolDispatcher;
use aiperf_workloads::graph::tools::{
    OPENLAB_SUBMISSION_COMPLETION_EVIDENCE, ToolDispatchContext, ToolDispatchRequest,
    ToolDispatchResult, ToolDispatcher, ToolNodeControl, execute_tool_node,
};
use bytes::Bytes;

fn tool_node(semantics: ToolExecutionSemantics, commands: &[&str], call_ids: &[&str]) -> ToolNode {
    ToolNode {
        output: "observation".into(),
        commands: commands.iter().map(|command| (*command).into()).collect(),
        tool_call_ids: call_ids.iter().map(|call_id| (*call_id).into()).collect(),
        dispositions: Vec::new(),
        execution_semantics: semantics,
        timeout_ns: Some(42),
    }
}

fn dispositioned_node(
    commands: &[&str],
    call_ids: &[&str],
    dispositions: Vec<aiperf_core::model::graph::model::RecordedToolDisposition>,
) -> ToolNode {
    ToolNode {
        dispositions,
        // The shared helper's 42ns cap suits fake dispatchers; a real
        // sandbox needs a usable deadline.
        timeout_ns: Some(5_000_000_000),
        ..tool_node(
            ToolExecutionSemantics::OpenlabRecordedReplay,
            commands,
            call_ids,
        )
    }
}

fn disposition(
    disposition: aiperf_core::model::graph::model::ToolDisposition,
    exit_code: Option<i32>,
) -> aiperf_core::model::graph::model::RecordedToolDisposition {
    aiperf_core::model::graph::model::RecordedToolDisposition {
        disposition,
        exit_code,
        output_blake3: None,
    }
}

#[tokio::test(flavor = "current_thread")]
async fn poll_submit_denied_and_interrupted_never_dispatch() {
    use aiperf_core::model::graph::model::ToolDisposition as D;
    let dispatcher = InMemoryToolDispatcher::from_results([ToolDispatchResult::completed(
        "call-work",
        0,
        Bytes::from_static(b"worked"),
    )]);
    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &dispositioned_node(
            &["work", "observe", "refuse", "stop", "quit"],
            &[
                "call-work",
                "call-poll",
                "call-denied",
                "call-interrupt",
                "call-submit",
            ],
            vec![
                disposition(D::Execute, Some(0)),
                disposition(D::Poll, None),
                disposition(D::RecordedDenied, None),
                disposition(D::Interrupted, None),
                disposition(D::Submit, None),
            ],
        ),
        &|_| {},
    )
    .await
    .expect("dispositions execute");
    assert_eq!(
        execution.control.completion_evidence(),
        Some(aiperf_workloads::graph::tools::RECORDED_SUBMISSION_COMPLETION_EVIDENCE),
        "the submit disposition completes the trace"
    );
    let kinds: Vec<_> = execution
        .evidence
        .iter()
        .map(|entry| (entry.disposition, entry.measured))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (D::Execute, true),
            (D::Poll, false),
            (D::RecordedDenied, false),
            (D::Interrupted, false),
            (D::Submit, false),
        ],
        "only the execute disposition dispatches"
    );
    // The submit ends the node; the interrupted call still reports evidence
    // before it. One live dispatch happened, so one result was consumed.
    assert_eq!(execution.evidence[0].exit_code, Some(0));
}

#[tokio::test(flavor = "current_thread")]
async fn a_live_outcome_diverging_from_the_recording_is_labelled() {
    use aiperf_core::model::graph::model::ToolDisposition as D;
    let recorded_output = Bytes::from_static(b"recorded");
    let dispatcher = InMemoryToolDispatcher::from_results([
        ToolDispatchResult::completed("call-exit", 1, Bytes::from_static(b"live")),
        ToolDispatchResult::completed("call-output", 0, Bytes::from_static(b"live")),
        ToolDispatchResult::completed("call-clean", 0, Bytes::from_static(b"live")),
    ]);
    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &dispositioned_node(
            &["exit-code", "output-bytes", "clean"],
            &["call-exit", "call-output", "call-clean"],
            vec![
                disposition(D::Execute, Some(0)),
                aiperf_core::model::graph::model::RecordedToolDisposition {
                    disposition: D::Execute,
                    exit_code: Some(0),
                    output_blake3: Some(blake3::hash(&recorded_output).to_hex().to_string()),
                },
                aiperf_core::model::graph::model::RecordedToolDisposition {
                    disposition: D::Execute,
                    exit_code: Some(0),
                    output_blake3: Some(blake3::hash(b"live").to_hex().to_string()),
                },
            ],
        ),
        &|_| {},
    )
    .await
    .expect("divergence is evidence, not an error");
    let diverged: Vec<bool> = execution
        .evidence
        .iter()
        .map(|entry| entry.diverged)
        .collect();
    assert_eq!(diverged, vec![true, true, false]);
    assert!(execution.evidence.iter().all(|entry| entry.measured));
}

#[tokio::test(flavor = "current_thread")]
async fn a_policy_synthetic_observation_is_marked_unmeasured() {
    let sandbox = std::rc::Rc::new(LocalSessionSandbox::with_tokio_processes(
        WorkspaceSpec::image_native("/tmp", vec!["bash".into(), "-c".into()], 5_000_000_000),
        RealClock::new(),
        4096,
    ));
    sandbox.open().await.unwrap();
    let dispatcher = aiperf_workloads::graph::tools::EnvironmentToolDispatcher::new(
        sandbox.clone(),
        std::rc::Rc::new(aiperf_workloads::graph::tools::GuardedToolCommandPolicy),
    );
    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &dispositioned_node(
            &["pip install requests", "true"],
            &["call-installer", "call-true"],
            vec![
                disposition(
                    aiperf_core::model::graph::model::ToolDisposition::Execute,
                    None,
                ),
                disposition(
                    aiperf_core::model::graph::model::ToolDisposition::Execute,
                    None,
                ),
            ],
        ),
        &|_| {},
    )
    .await
    .expect("policy observations execute");
    assert!(execution.evidence[0].is_synthetic_observation);
    assert_eq!(execution.evidence[0].exit_code, Some(127));
    assert!(!execution.evidence[1].is_synthetic_observation);
    assert_eq!(execution.evidence[1].exit_code, Some(0));
    sandbox.close().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn openlab_submission_preserves_the_tail_and_stops_the_batch() {
    let dispatcher = InMemoryToolDispatcher::from_results([
        ToolDispatchResult::completed(
            "call-submit",
            0,
            Bytes::from_static(b"  COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT  \nline one\nline two\n"),
        ),
        ToolDispatchResult::completed("call-skipped", 0, Bytes::from_static(b"must not execute")),
    ]);
    let observed = RefCell::new(Vec::new());

    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &tool_node(
            ToolExecutionSemantics::OpenlabRecordedReplay,
            &["submit", "mutate-after-submit"],
            &["call-submit", "call-skipped"],
        ),
        &|result| observed.borrow_mut().push(result.clone()),
    )
    .await
    .expect("the submission is a successful tool-node outcome");

    assert_eq!(
        execution.control.completion_evidence(),
        Some(OPENLAB_SUBMISSION_COMPLETION_EVIDENCE)
    );
    let observations: serde_json::Value =
        serde_json::from_str(&execution.output).expect("structured observation JSON");
    assert_eq!(observations.as_array().map(Vec::len), Some(1));
    assert_eq!(observations[0]["role"], "exit");
    assert_eq!(observations[0]["tool_call_id"], "call-submit");
    assert_eq!(observations[0]["content"], "line one\nline two\n");
    assert_eq!(
        observations[0]["extra"]["submission"],
        "line one\nline two\n"
    );
    assert_eq!(observed.borrow().len(), 1);

    let remaining = dispatcher
        .dispatch(
            ToolDispatchRequest::new("call-skipped", "mutate-after-submit"),
            &ToolDispatchContext::default(),
        )
        .await
        .expect("submission leaves later authored commands undispatched");
    assert_eq!(remaining.output, Bytes::from_static(b"must not execute"));
}

#[tokio::test(flavor = "current_thread")]
async fn nonzero_openlab_marker_is_an_observation_and_the_batch_continues() {
    let dispatcher = InMemoryToolDispatcher::from_results([
        ToolDispatchResult::completed(
            "call-failed-submit",
            7,
            Bytes::from_static(b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nnot submitted"),
        ),
        ToolDispatchResult::completed("call-next", 0, Bytes::from_static(b"continued")),
    ]);
    let observed = RefCell::new(Vec::new());

    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &tool_node(
            ToolExecutionSemantics::OpenlabRecordedReplay,
            &["false-submit", "next"],
            &["call-failed-submit", "call-next"],
        ),
        &|result| observed.borrow_mut().push(result.clone()),
    )
    .await
    .expect("a failed marker command remains an ordinary result");

    assert_eq!(execution.control, ToolNodeControl::Continue);
    let observations: serde_json::Value =
        serde_json::from_str(&execution.output).expect("structured observation JSON");
    assert_eq!(observations.as_array().map(Vec::len), Some(2));
    assert_eq!(observations[0]["role"], "tool");
    assert_eq!(observations[0]["extra"]["returncode"], 7);
    assert_eq!(observations[1]["tool_call_id"], "call-next");
    assert_eq!(observed.borrow().len(), 2);
}

#[tokio::test(flavor = "current_thread")]
async fn openlab_timeout_projects_minus_one_exception_and_result_flags() {
    let mut timed_out = ToolDispatchResult::completed(
        "call-timeout",
        124,
        Bytes::from_static(b"partial timeout output"),
    );
    timed_out.is_timed_out = true;
    timed_out.is_output_truncated = true;
    let dispatcher = InMemoryToolDispatcher::from_results([timed_out]);

    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &tool_node(
            ToolExecutionSemantics::OpenlabRecordedReplay,
            &["slow"],
            &["call-timeout"],
        ),
        &|_| {},
    )
    .await
    .expect("timeouts are terminal command results, not dispatch failures");

    let observations: serde_json::Value =
        serde_json::from_str(&execution.output).expect("structured observation JSON");
    assert_eq!(observations[0]["extra"]["returncode"], -1);
    assert_eq!(observations[0]["extra"]["is_timed_out"], true);
    assert_eq!(observations[0]["extra"]["is_output_truncated"], true);
    assert_eq!(
        observations[0]["extra"]["exception_info"],
        "An error occurred while executing the command: command timed out"
    );
    assert_eq!(
        observations[0]["content"],
        "<exception>An error occurred while executing the command: command timed out</exception>\n<returncode>-1</returncode>\n<output>\npartial timeout output</output>"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn standard_execution_does_not_interpret_the_openlab_marker() {
    let dispatcher = InMemoryToolDispatcher::from_results([
        ToolDispatchResult::completed(
            "call-first",
            0,
            Bytes::from_static(b"COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nanswer"),
        ),
        ToolDispatchResult::completed("call-second", 0, Bytes::from_static(b"continued")),
    ]);
    let observed = RefCell::new(Vec::new());

    let execution = execute_tool_node(
        &dispatcher,
        "tool",
        &tool_node(
            ToolExecutionSemantics::Standard,
            &["first", "second"],
            &["call-first", "call-second"],
        ),
        &|result| observed.borrow_mut().push(result.clone()),
    )
    .await
    .expect("standard execution concatenates raw output");

    assert_eq!(execution.control, ToolNodeControl::Continue);
    assert_eq!(
        execution.output,
        "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nanswercontinued"
    );
    assert_eq!(observed.borrow().len(), 2);
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn refused_detaching_command_does_not_spawn_a_local_shell() {
    use std::cell::Cell;

    use aiperf_workloads::graph::tools::{
        LocalProcessRequest, ProcessSession, ProcessSpawner, ToolSandboxError,
    };

    struct SpawnCounter {
        count: Rc<Cell<usize>>,
    }

    #[async_trait::async_trait(?Send)]
    impl ProcessSpawner for SpawnCounter {
        async fn spawn(
            &self,
            _request: LocalProcessRequest,
        ) -> Result<Box<dyn ProcessSession>, ToolSandboxError> {
            self.count.set(self.count.get() + 1);
            Err(ToolSandboxError::new("test process spawner was invoked"))
        }
    }

    let root = tempfile::tempdir().expect("private workspace");
    let spawn_count = Rc::new(Cell::new(0));
    let sandbox = LocalSessionSandbox::new(
        WorkspaceSpec::image_native(
            root.path().to_string_lossy(),
            vec!["bash".into(), "-c".into()],
            5_000_000_000,
        ),
        Rc::new(SimClock::new()),
        Rc::new(SpawnCounter {
            count: spawn_count.clone(),
        }),
        4096,
    );

    let error = sandbox
        .run("/usr/bin/setsid --fork true", None)
        .await
        .expect_err("path-qualified detacher must be refused");
    assert!(error.to_string().contains("refused sandbox admission"));
    assert_eq!(
        spawn_count.get(),
        0,
        "admission must refuse an idle sandbox before creating its shell"
    );

    let error = sandbox
        .run("printf control", None)
        .await
        .expect_err("the control reaches the instrumented spawner");
    assert_eq!(error.to_string(), "test process spawner was invoked");
    assert_eq!(
        spawn_count.get(),
        1,
        "the allowed-command control proves the spawn counter is live"
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn installer_shell_refusal_reaches_real_dispatch_without_sandbox_effects() {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().expect("private workspace");
    let marker = root.path().join("installer-ran");
    let bin = root.path().join("bin");
    std::fs::create_dir(&bin).unwrap();
    // If policy regresses, these harmless stand-ins record execution instead of installing.
    for name in ["pip", "pip3", "apt-get"] {
        let path = bin.join(name);
        std::fs::write(
            &path,
            format!("#!/bin/sh\nprintf unexpected > '{}'\n", marker.display()),
        )
        .unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let sandbox = Rc::new(LocalSessionSandbox::with_tokio_processes(
        WorkspaceSpec::image_native(
            root.path().to_string_lossy(),
            vec!["bash".into(), "-c".into()],
            5_000_000_000,
        ),
        RealClock::new(),
        4096,
    ));
    sandbox.open().await.unwrap();
    for verb in ["disown", "setsid", "nohup"] {
        let command = format!("sleep 1 & f(){{ {verb}; }}; f");
        assert!(
            sandbox.run(&command, None).await.is_err(),
            "must refuse function-body detachment before execution"
        );
    }
    for command in [
        "/usr/bin/setsid --fork true",
        "/bin/setsid --fork true",
        "/usr/bin/nohup true",
    ] {
        let command = format!("{command}; printf unexpected > '{}'", marker.display());
        assert!(
            sandbox.run(&command, None).await.is_err(),
            "must refuse absolute-path detachment before execution"
        );
        assert!(!marker.exists(), "refusal must precede sandbox execution");
    }
    let dispatcher =
        EnvironmentToolDispatcher::new(sandbox.clone(), Rc::new(GuardedToolCommandPolicy));
    let control = dispatcher
        .dispatch(
            ToolDispatchRequest::new("control", "printf control"),
            &ToolDispatchContext::default(),
        )
        .await
        .unwrap();
    assert_eq!(control.exit_code, 0);
    assert_eq!(control.output, Bytes::from_static(b"control"));

    for command in [
        "bash -c 'pip install requests'",
        "bash -euo pipefail -c 'pip install requests'",
        "bash -co pipefail 'pip install requests'",
        "bash +c 'pip install requests'",
        "bash +x -c 'pip install requests'",
        "bash +o posix -c 'pip install requests'",
        "bash +O extglob -c 'pip install requests'",
        "zsh --emulate sh -c 'pip install requests'",
        "echo $((pip install requests) )",
        "sh -c 'apt-get install -y curl'",
        "zsh -c 'pip3 install requests'",
        "bash --command 'pip install requests'",
        "( pip install requests )",
        "{ pip install requests; }",
        "PAYLOAD='pip install requests'; bash -c \"$PAYLOAD\"",
        "bash -c 'if pip install requests; then :; fi'",
        "bash -c '! pip install requests'",
        "bash -c 'time pip install requests'",
        "bash -c 'case x in x) pip install requests;; esac'",
        "bash -c '> /dev/null pip install requests'",
        "bash -c '2>/dev/null pip install requests'",
        "bash >/dev/null -c 'pip install requests'",
        "bash 2>&1 -c 'pip install requests'",
        "bash &>/dev/null -c 'pip install requests'",
        "bash -c 'p{ip,ip3} install requests'",
        "bash -c >/dev/null 'pip install requests'",
        "{>/dev/null pip install requests;}",
        "bash -c 'pi\\\np install requests'",
        "bash \\\n-c 'pip install requests'",
        "bash -c 'if eval \"pip install requests\"; then :; fi'",
    ] {
        let command = format!("PATH='{}':$PATH; {command}", bin.display());
        let execution = execute_tool_node(
            &dispatcher,
            "tool",
            &tool_node(
                ToolExecutionSemantics::OpenlabRecordedReplay,
                &[&command],
                &["installer"],
            ),
            &|_| {},
        )
        .await
        .unwrap();
        let observation: serde_json::Value = serde_json::from_str(&execution.output).unwrap();
        assert_eq!(observation[0]["extra"]["returncode"], 127);
        assert!(
            observation[0]["content"]
                .as_str()
                .unwrap()
                .contains("recorded-agent replay blocked an installer command")
        );
        assert!(!marker.exists(), "refusal must precede sandbox execution");
    }
    sandbox.close().await.unwrap();
}
