// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic terminal observation, kill and reap settlement controls.

use super::*;

#[test]
fn completed_command_observed_after_deadline_times_out() {
    let mut wait = ScriptedWait::new();
    let clock = wait.clock();
    let mut process =
        FakeDockerExec::new(clock.clone(), [DockerExecState::Succeeded]).advance_terminal_to(100);
    let was_removed = Cell::new(false);
    let mut remove = |_: &str, _: Duration| {
        was_removed.set(true);
        Ok(())
    };

    let result = drive_docker_exec(
        clock,
        &mut process,
        "agent-container",
        EvalExecutionPhase::Agent,
        Duration::from_nanos(100),
        &mut remove,
        &mut wait,
    );

    assert_eq!(
        result,
        Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Agent,
            timeout: Duration::from_nanos(100),
        })
    );
    assert!(was_removed.get());
    assert!(!process.was_killed.get());
    assert!(
        wait.log.is_empty(),
        "a terminal observed at the deadline settles without waiting"
    );
}

#[test]
fn failed_command_observed_after_deadline_also_times_out() {
    let mut wait = ScriptedWait::new();
    let clock = wait.clock();
    let mut process = FakeDockerExec::new(
        clock.clone(),
        [DockerExecState::Failed("exit status: 1".to_owned())],
    )
    .advance_terminal_to(100);
    let was_removed = Cell::new(false);
    let mut remove = |_: &str, _: Duration| {
        was_removed.set(true);
        Ok(())
    };

    let result = drive_docker_exec(
        clock,
        &mut process,
        "agent-container",
        EvalExecutionPhase::Agent,
        Duration::from_nanos(100),
        &mut remove,
        &mut wait,
    );

    assert_eq!(
        result,
        Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Agent,
            timeout: Duration::from_nanos(100),
        })
    );
    assert!(was_removed.get());
    assert!(!process.was_killed.get());
    assert!(
        wait.log.is_empty(),
        "a terminal observed at the deadline settles without waiting"
    );
}

#[test]
fn kill_failure_returns_typed_terminal_uncertainty_after_removal() {
    let mut wait = ScriptedWait::new();
    let clock = wait.clock();
    let mut process = FakeDockerExec::new(clock.clone(), [DockerExecState::Running]).kill_fails();
    let was_removed = Cell::new(false);
    let mut remove = |_: &str, _: Duration| {
        was_removed.set(true);
        Ok(())
    };

    let result = drive_docker_exec(
        clock,
        &mut process,
        "agent-container",
        EvalExecutionPhase::Agent,
        Duration::from_nanos(10),
        &mut remove,
        &mut wait,
    );

    assert!(matches!(
        result,
        Err(EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Agent,
            container,
            ..
        }) if container == "agent-container"
    ));
    assert!(was_removed.get());
    assert_eq!(wait.log, timed_out_reap_waits());
}

#[test]
fn reap_deadline_returns_typed_terminal_uncertainty_after_removal() {
    let mut wait = ScriptedWait::new();
    let clock = wait.clock();
    let mut process = FakeDockerExec::new(clock.clone(), [DockerExecState::Running]);
    let was_removed = Cell::new(false);
    let mut remove = |_: &str, _: Duration| {
        was_removed.set(true);
        Ok(())
    };

    let result = drive_docker_exec(
        clock,
        &mut process,
        "agent-container",
        EvalExecutionPhase::Agent,
        Duration::from_nanos(10),
        &mut remove,
        &mut wait,
    );

    assert!(matches!(
        result,
        Err(EvalExecutionError::TerminalUncertainty {
            phase: EvalExecutionPhase::Agent,
            container,
            ..
        }) if container == "agent-container"
    ));
    assert!(was_removed.get());
    assert!(process.was_killed.get());
    assert_eq!(wait.log, timed_out_reap_waits());
}

/// The waits a never-exiting client requests under a 10 ns exec deadline: one
/// wait to the deadline, then reap polls across the full terminal cleanup
/// bound.
fn timed_out_reap_waits() -> Vec<Duration> {
    let poll = Duration::from_nanos(DOCKER_EXEC_POLL_NS as u64);
    let polls = (TERMINAL_DOCKER_CLEANUP_NS / DOCKER_EXEC_POLL_NS) as usize;
    std::iter::once(Duration::from_nanos(10))
        .chain(std::iter::repeat_n(poll, polls))
        .collect()
}
