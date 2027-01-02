// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeSet;

use aiperf_core::config::model::{BenchmarkConfig, BenchmarkRun, PlannedReplayTrace};
use aiperf_workloads::static_validation::RunRole;

fn run_with_assignments(assignments: BTreeSet<PlannedReplayTrace>) -> BenchmarkRun {
    BenchmarkRun {
        benchmark_id: "role-validation".into(),
        artifact_dir: "/tmp/role-validation".into(),
        cfg: BenchmarkConfig::default(),
        cli_command: None,
        label: String::new(),
        random_seed: None,
        planned_replay_traces: assignments,
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    }
}

#[test]
fn initial_python_run_rejects_controller_replay_assignments() {
    let assignments = BTreeSet::from([PlannedReplayTrace {
        worker_group_id: 0,
        template_trace_id: None,
        trajectory_id: "trajectory-1".into(),
        trace_id: "trace-1".into(),
    }]);

    let error = RunRole::InitialPython
        .validate(&run_with_assignments(assignments))
        .expect_err("Python must not forge controller replay assignments");

    assert!(
        error.to_string().contains("planned_replay_traces"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn worker_group_run_rejects_an_assignment_for_another_authenticated_group() {
    let assignments = BTreeSet::from([PlannedReplayTrace {
        worker_group_id: 1,
        template_trace_id: None,
        trajectory_id: "trajectory-1".into(),
        trace_id: "trace-1".into(),
    }]);

    let error = RunRole::WorkerGroup {
        worker_group_id: 0,
        worker_group_count: 2,
    }
    .validate(&run_with_assignments(assignments))
    .expect_err("worker groups must receive only their own assignments");

    assert!(
        error
            .to_string()
            .contains("authenticated for worker group 0"),
        "unexpected error: {error:#}"
    );
}

#[test]
fn only_a_worker_group_run_may_carry_controller_authored_corpus_bounds() {
    let mut run = run_with_assignments(BTreeSet::new());
    run.authored_corpus_bounds = Some(aiperf_core::config::model::AuthoredCorpusBounds {
        profiling_request_cap: Some(10),
    });

    let error = RunRole::InitialPython
        .validate(&run)
        .expect_err("an authored request must not forge its corpus identity");
    assert!(
        error.to_string().contains("authored_corpus_bounds"),
        "unexpected error: {error:#}"
    );

    RunRole::WorkerGroup {
        worker_group_id: 0,
        worker_group_count: 2,
    }
    .validate(&run)
    .expect("the controller writes these bounds into every worker-group run");
}
