// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A SLURM rank refuses an allocation the controller cannot address.
//!
//! The allocation is authoritative for topology: `run_controller` overrides any
//! authored `--worker-groups` with `SLURM_NTASKS - 1`. The controller's
//! admission, however, is `worker_group_count_for_run`, which clamps
//! `runtime.worker_groups` to `MAX_WORKER_GROUPS`. Surplus joins or credit
//! frames normally abort loudly. An over-wide allocation is refused with a
//! runtime-failure exit 1 before material is acquired, for the controller rank,
//! worker ranks and the launcher alike. Generated scripts
//! refuse this width, and hand-written allocations are refused before launcher
//! material minting and again at rank startup.

#![cfg(all(unix, feature = "distributed"))]

use std::process::{Command, Output};

use aiperf_core::config::model::MAX_WORKER_GROUPS;

/// Run `aiperf slurm run` as the controller rank with a fabricated allocation
/// environment. The config path cannot exist: the width check runs before the
/// configuration is read, so a refusal proves the rank never got that far.
fn rank(ntasks: u32) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["slurm", "run", "--config", "/nonexistent/benchmark.yaml"])
    .env_remove("SLURM_STEP_ID")
    .env_remove("SLURM_STEPID")
    .env("SLURM_JOB_ID", "424242")
    .env("SLURM_PROCID", "0")
    .env("SLURM_JOB_NODELIST", "node01")
    .env("SLURM_NTASKS", ntasks.to_string())
    .env_remove("SLURM_STEP_NODELIST")
    .env_remove("AIPERF_SLURM_CONTROLLER_HOST")
    .env_remove("AIPERF_DISTRIBUTED_CONTROLLER_ADDR")
    .env_remove(aiperf_core::protocol::controller::join::DISTRIBUTED_TRUST_ENV)
    .env_remove("AIPERF_PRIVATE_BOOTSTRAP")
    .env_remove("AIPERF_PRIVATE_BOOTSTRAP_FILE")
    .env_remove("AIPERF_CONTROLLER_PRIVATE_BOOTSTRAP_FILE")
    .output()
    .expect("spawn aiperf slurm run")
}

#[test]
fn the_allocation_launcher_refuses_width_before_minting_or_launching() {
    let dir = tempfile::tempdir().unwrap();
    let run_dir = dir.path().join("not-created");
    let ntasks = MAX_WORKER_GROUPS + 2;
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["slurm", "run", "--launch", "--config"])
    .arg(dir.path().join("missing.yaml"))
    .arg("--run-dir")
    .arg(&run_dir)
    .env_remove("SLURM_STEP_ID")
    .env_remove("SLURM_STEPID")
    .env_remove("SLURM_PROCID")
    .env("SLURM_JOB_ID", "424242")
    .env("SLURM_NTASKS", ntasks.to_string())
    .output()
    .expect("run over-wide allocation launcher");
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!("SLURM_NTASKS={ntasks}")),
        "{stderr}"
    );
    assert!(stderr.contains("controller addresses at most"), "{stderr}");
    assert!(!stderr.contains("SLURM Config v2 source"), "{stderr}");
    assert!(
        !run_dir.exists(),
        "width refusal must precede material preparation"
    );
}

/// `SLURM_NTASKS=1026` is 1025 worker groups — one past the controller's
/// `MAX_WORKER_GROUPS` (1024) bound. The rank must name the bound and the
/// allocation width it refused, before acquiring material or starting work.
#[test]
fn an_allocation_wider_than_the_worker_group_bound_is_refused() {
    let ntasks = MAX_WORKER_GROUPS + 2;
    let output = rank(ntasks);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "an over-wide allocation is a runtime failure, not a usage error:\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("at most {MAX_WORKER_GROUPS}")),
        "the refusal must name the controller's worker-group bound:\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(&format!("SLURM_NTASKS={ntasks}")),
        "the refusal must name the allocation width it refused:\nstderr:\n{stderr}"
    );
}

/// `SLURM_NTASKS=1025` is exactly 1024 worker groups — the addressable bound.
/// The width check must not fire (the rank proceeds to the missing-material
/// failure), so the bound is not off by one.
#[test]
fn the_addressable_bound_itself_is_not_refused() {
    let output = rank(MAX_WORKER_GROUPS + 1);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(
        stderr.contains("invalid distributed join data"),
        "the addressable bound must reach missing material: {stderr}"
    );
    assert!(
        !stderr.contains(&format!("at most {MAX_WORKER_GROUPS}")),
        "the addressable worker-group bound must not be refused: {stderr}"
    );
}
