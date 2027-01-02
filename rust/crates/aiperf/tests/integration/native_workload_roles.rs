// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The native workload roles and launchers are reachable from the installed
//! binary without Python.
//!
//! The Kubernetes operator's JobSet runs the native `controller` and
//! `worker-group` roles directly (the `aiperf_kube` operator's JobSet
//! helpers), and `aiperf slurm run` dispatches rank 0 into the native
//! `profile` path and every other rank into the native worker group (the
//! `aiperf` SLURM module). These pins hold that surface and prove that no
//! path delegates to Python.

use std::process::{Command, Output};

fn aiperf(args: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    // No role may delegate to Python. Point the delegation seam at a path that
    // cannot exist so any delegation fails loudly instead of silently
    // succeeding on the host's interpreter.
    .env("AIPERF_PYTHON", "this-python-does-not-exist")
    // The role entry points read the SLURM allocation environment. Clear the
    // variables this host might carry so every pin sees the documented
    // absence path rather than an inherited allocation.
    .env_remove("SLURM_PROCID")
    .env_remove("SLURM_NTASKS")
    .env_remove("SLURM_JOB_ID")
    .env_remove("SLURM_STEP_ID")
    .env_remove("SLURM_NODELIST")
    .env_remove("SLURM_STEP_NODELIST")
    .env_remove("SLURM_JOB_NODELIST")
    .env_remove("AIPERF_SLURM_CONTROLLER_HOST")
    .output()
    .expect("spawn aiperf")
}

fn stdout_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr_of(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// The two workload roles the Kubernetes operator and `aiperf slurm run`
/// launch are native subcommands of the installed binary. Their help is
/// rendered by the native parser, exits 0, and needs no Python interpreter.
#[test]
fn native_workload_roles_are_reachable_without_python() {
    for (role, about) in [
        (
            "controller",
            "Run the distributed controller role (internal)",
        ),
        (
            "worker-group",
            "Run one distributed worker group role (internal)",
        ),
    ] {
        let output = aiperf(&[role, "--help"]);
        assert_eq!(
            output.status.code(),
            Some(0),
            "`aiperf {role} --help` must succeed:\nstderr:\n{}",
            stderr_of(&output),
        );
        assert!(
            output.stderr.is_empty(),
            "`aiperf {role} --help` must not write to stderr:\n{}",
            stderr_of(&output),
        );
        let stdout = stdout_of(&output);
        assert!(
            stdout.contains(about),
            "`aiperf {role} --help` must carry the native role description `{about}`:\n{stdout}"
        );
        assert!(
            stdout.contains(&format!("Usage: aiperf {role}")),
            "`aiperf {role} --help` must render a native usage line:\n{stdout}"
        );
    }
}

/// The controller role is a native leaf of the installed binary: it parses its
/// own surface and then reports the missing mounted run itself, rather than
/// falling through to an unknown command or delegating to Python.
///
/// The observed exit code is `1`, not the `2` the exit-code policy assigns to
/// a missing required argument: `--benchmark-run` is declared optional at the
/// clap layer and validated in `benchmark_run_path`
/// (the `aiperf` distributed-role module). This pin records that behaviour;
/// the exit-code policy lists it as a documented exception.
#[test]
fn controller_role_requires_its_mounted_run() {
    let output = aiperf(&["controller"]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "`aiperf controller` without a mounted run must fail at the role:\nstdout:\n{}\nstderr:\n{}",
        stdout_of(&output),
        stderr_of(&output),
    );
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("`aiperf controller` requires `--benchmark-run <path>`"),
        "`aiperf controller` must name its required option: {stderr}"
    );
}

/// `aiperf slurm run` is a native leaf: outside an allocation it reaches its
/// own topology resolution and fails as a runtime error (exit 1) naming the
/// missing `SLURM_*` contract. An unknown command would exit 2 instead, so this
/// distinguishes a real native command from a fallthrough.
#[cfg(feature = "distributed")]
#[test]
fn slurm_run_is_a_native_command_that_reads_the_allocation_environment() {
    let output = aiperf(&["slurm", "run", "--config", "/definitely/not/a/config.json"]);
    assert_eq!(
        output.status.code(),
        Some(1),
        "`aiperf slurm run` outside an allocation must be a runtime failure:\nstdout:\n{}\nstderr:\n{}",
        stdout_of(&output),
        stderr_of(&output),
    );
    let stderr = stderr_of(&output);
    assert!(
        stderr.contains("SLURM"),
        "`aiperf slurm run` must report the SLURM allocation contract it needs: {stderr}"
    );
    assert!(
        stderr.contains("SLURM_PROCID"),
        "`aiperf slurm run` must name the first missing SLURM variable: {stderr}"
    );
}
