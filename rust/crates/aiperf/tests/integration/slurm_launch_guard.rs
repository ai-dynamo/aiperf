// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The SLURM allocation launcher runs in the allocation's batch process.
//!
//! `sbatch(1)`'s OUTPUT ENVIRONMENT VARIABLES list — the batch script's own
//! environment — documents `SLURM_PROCID`, `SLURM_LOCALID`, `SLURM_NODEID` and
//! `SLURM_TASK_PID`, and does not document `SLURM_STEP_ID`/`SLURM_STEPID`.
//! Refusing the launcher on rank therefore rejects the one process the
//! generated sbatch script invokes (`aiperf::slurm::generate`
//! emits `exec aiperf slurm run --launch ...`), and every generated script
//! fails before minting any material. Only step identity may refuse it.

#![cfg(all(unix, feature = "distributed"))]

use std::path::Path;
use std::process::{Command, Output};

/// Run `aiperf slurm run --launch` with a fabricated allocation environment.
///
/// The default config path cannot exist: reaching the configuration read is the
/// observable proof that the launcher was not refused earlier. `extra` is
/// appended after the valid `--config`/`--run-dir` pair so a case can add an
/// option the launcher must classify.
fn launch(run_dir: &Path, allocation: &[(&str, &str)], extra: &[&str]) -> Output {
    launch_with_config(
        Path::new("/nonexistent/benchmark.yaml"),
        run_dir,
        allocation,
        extra,
    )
}

/// The same launcher with an explicit Config v2 source path.
fn launch_with_config(
    config: &Path,
    run_dir: &Path,
    allocation: &[(&str, &str)],
    extra: &[&str],
) -> Output {
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["slurm", "run", "--launch", "--config"])
        .arg(config)
        .arg("--run-dir")
        .arg(run_dir)
        .args(extra)
        // Step identity is the contract under test; clear whatever a host or a
        // nested allocation might carry before applying the case.
        .env_remove("SLURM_STEP_ID")
        .env_remove("SLURM_STEPID")
        .env_remove("SLURM_TASK_PID")
        .env_remove("SLURM_PROCID")
        .env_remove("SLURM_LOCALID")
        .env_remove("SLURM_NODEID")
        .env("SLURM_JOB_ID", "424242")
        .env("SLURM_NTASKS", "3")
        .env("AIPERF_PYTHON", "this-python-does-not-exist");
    for (key, value) in allocation {
        command.env(key, value);
    }
    command.output().expect("spawn aiperf slurm run --launch")
}

/// The batch process carries rank zero and no step identity. It must reach the
/// configuration read; refusing it strands every generated sbatch script.
#[test]
fn batch_process_with_rank_zero_reaches_the_configuration() {
    let directory = tempfile::tempdir().expect("temporary run directory");
    let output = launch(
        directory.path(),
        &[
            ("SLURM_PROCID", "0"),
            ("SLURM_LOCALID", "0"),
            ("SLURM_NODEID", "0"),
            // `sbatch(1)` documents this for the batch script too, so it must
            // not be what refuses the launcher.
            ("SLURM_TASK_PID", "1234"),
        ],
        &[],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("cannot recurse"),
        "rank zero alone must not refuse the allocation's batch process:\nstderr:\n{stderr}"
    );
    assert_eq!(
        output.status.code(),
        Some(1),
        "an unreadable config is a runtime failure:\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("SLURM Config v2 source"),
        "the batch process must reach configuration parsing:\nstderr:\n{stderr}"
    );
}

/// Refusals retain the authored spelling as well as the resolved target.
#[test]
fn symlinked_non_regular_config_names_both_paths() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("not-a-file");
    std::fs::create_dir(&target).unwrap();
    let link = directory.path().join("authored.yaml");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let output = launch_with_config(&link, &directory.path().join("private"), &[], &[]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(&link.display().to_string()), "{stderr}");
    assert!(
        stderr.contains(&target.canonicalize().unwrap().display().to_string()),
        "{stderr}"
    );
    assert!(stderr.contains("must be a regular file"), "{stderr}");
    assert!(!directory.path().join("private").exists());
}

/// The rank reader must receive the same resolved source the launcher read.
#[test]
fn symlinked_config_is_forwarded_to_srun_as_its_resolved_path() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("real.yaml");
    std::fs::write(
        &target,
        "schemaVersion: '2.0'\nbenchmark:\n  model: mock-model\n\
         \x20 tokenizer: {name: builtin}\n\
         \x20 endpoint: {url: http://127.0.0.1:9}\n\
         \x20 dataset: {prompts: {isl: 8, osl: 4}}\n\
         \x20 phases: {type: concurrency, concurrency: 1, requests: 1}\n",
    )
    .unwrap();
    let link = directory.path().join("link.yaml");
    symlink(&target, &link).unwrap();
    let capture = directory.path().join("srun-args");
    let stub = directory.path().join("srun");
    std::fs::write(
        &stub,
        r#"#!/bin/sh
for value in "${AIPERF_WORKER_GROUP_BOOTSTRAP_FD-unset}" "${AIPERF_CONTROLLER_LISTENER_FD-unset}" "${AIPERF_CONTROLLER_ARTIFACT_LISTENER_FD-unset}" "${AIPERF_CONTROLLER_SCRATCH_HOLD_FD-unset}"; do
    [ "$value" = unset ] || exit 91
done
printf '%s\n' "$@" > "$AIPERF_TEST_SRUN_ARGS"
exit "${AIPERF_TEST_SRUN_EXIT:-0}"
"#,
    )
    .unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    let path = std::env::join_paths(std::iter::once(directory.path().to_owned()).chain(
        std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()),
    ))
    .unwrap();
    let output = launch_with_config(
        &link,
        &directory.path().join("private"),
        &[
            ("PATH", path.to_str().unwrap()),
            ("AIPERF_TEST_SRUN_ARGS", capture.to_str().unwrap()),
            ("AIPERF_WORKER_GROUP_BOOTSTRAP_FD", "99"),
            ("AIPERF_CONTROLLER_LISTENER_FD", "98"),
            ("AIPERF_CONTROLLER_ARTIFACT_LISTENER_FD", "97"),
            ("AIPERF_CONTROLLER_SCRATCH_HOLD_FD", "96"),
        ],
        &[],
    );
    assert!(output.status.success(), "{output:?}");
    let arguments = std::fs::read_to_string(&capture).unwrap();
    let arguments: Vec<_> = arguments.lines().collect();
    assert_eq!(arguments[4], "--config");
    assert_eq!(
        arguments[5],
        target.canonicalize().unwrap().to_str().unwrap()
    );
    assert_ne!(arguments[5], link.to_str().unwrap());
    let private = directory.path().join("private");
    assert_eq!(std::fs::read_dir(&private).unwrap().count(), 0);
    let failed = launch_with_config(
        &link,
        &private,
        &[
            ("PATH", path.to_str().unwrap()),
            ("AIPERF_TEST_SRUN_ARGS", capture.to_str().unwrap()),
            ("AIPERF_TEST_SRUN_EXIT", "17"),
        ],
        &[],
    );
    assert_eq!(failed.status.code(), Some(17), "{failed:?}");
    assert_eq!(std::fs::read_dir(private).unwrap().count(), 0);
}

/// A task inside an srun step is the recursion the guard exists to stop, and it
/// must be refused before any private material is minted.
#[test]
fn step_task_is_refused_as_recursion() {
    let directory = tempfile::tempdir().expect("temporary run directory");
    for marker in ["SLURM_STEP_ID", "SLURM_STEPID"] {
        let output = launch(
            directory.path(),
            &[("SLURM_PROCID", "1"), (marker, "7")],
            &[],
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(
            output.status.code(),
            Some(1),
            "{marker}: a nested launch is a runtime failure:\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains("cannot recurse"),
            "{marker}: a step task must be refused as recursion:\nstderr:\n{stderr}"
        );
        assert!(
            !stderr.contains("SLURM Config v2 source"),
            "{marker}: refusal must precede any configuration work:\nstderr:\n{stderr}"
        );
    }
}

#[test]
fn a_missing_required_launch_config_is_a_usage_error() {
    let directory = tempfile::tempdir().expect("temporary run directory");
    let output = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["slurm", "run", "--launch", "--run-dir"])
    .arg(directory.path())
    .env_remove("SLURM_STEP_ID")
    .env_remove("SLURM_STEPID")
    .env_remove("SLURM_TASK_PID")
    .env_remove("SLURM_PROCID")
    .env_remove("SLURM_LOCALID")
    .env_remove("SLURM_NODEID")
    .env("SLURM_JOB_ID", "424242")
    .env("SLURM_NTASKS", "3")
    .output()
    .expect("spawn launcher without required config");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(stderr.contains("--config"), "{stderr}");
    assert!(stderr.contains("required"), "{stderr}");
    assert!(
        stderr.contains("Usage: aiperf slurm run --launch "),
        "{stderr}"
    );
    assert!(!stderr.contains("reading SLURM Config v2 source"));
    assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 0);
}

#[test]
fn invalid_launch_run_directory_syntax_is_a_usage_error_before_config_read() {
    for path in ["relative-run-dir", "/nonexistent/../part2-run"] {
        let output = launch(Path::new(path), &[], &[]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(2), "{path}: {stderr}");
        assert!(stderr.contains("--run-dir"), "{path}: {stderr}");
        assert!(!stderr.contains("reading SLURM Config v2 source"));
    }
}

/// An unknown option is decided from argv alone, so the documented exit-code
/// policy (`docs/rust/reference/cli-exit-codes.md`) maps it to the usage-error `2`,
/// not the runtime-failure `1`. The sibling `slurm generate` leaf already
/// exits `2` for the same class of refusal; both leaves must agree.
#[test]
fn an_unknown_launch_option_is_a_usage_error() {
    let directory = tempfile::tempdir().expect("temporary run directory");
    let output = launch(directory.path(), &[], &["--bogus"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(2),
        "an unknown option is a usage error, not a runtime failure:\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("Usage: aiperf slurm run --launch ")
            && !stderr.contains("Usage: slurm-launch ")
            && stderr.contains("--bogus"),
        "the refusal must name the offending option:\nstderr:\n{stderr}"
    );
    assert!(
        !stderr.contains("reading SLURM Config v2 source"),
        "an argv refusal must precede any configuration work:\nstderr:\n{stderr}"
    );
}

/// The launch step reads its Config v2 source through the shared bounded,
/// regular-file-only reader. A raw `read_to_string` accepted a character device
/// as the empty document and blocked forever on a FIFO — after `sbatch` had
/// already granted the allocation, so the run burned its nodes with no
/// diagnostic.
#[test]
fn config_source_must_be_a_regular_file() {
    let directory = tempfile::tempdir().expect("temporary run directory");
    let output = launch_with_config(
        Path::new("/dev/null"),
        directory.path(),
        &[("SLURM_PROCID", "0")],
        &[],
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(
        output.status.code(),
        Some(1),
        "a non-regular config is a runtime failure:\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains("must be a regular file"),
        "a character device must be refused as a Config v2 source:\nstderr:\n{stderr}"
    );
}
