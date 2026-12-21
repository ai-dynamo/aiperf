// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Actual Docker-client cancellation, remote absence and OS reaping proofs.

use crate::execution::contracts::execution::DockerCommandCleanupFence;
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
#[cfg(unix)]
use aiperf_eval::docker::process_probe::docker_exec_captured;
use aiperf_eval::docker::process_probe::{docker_exec_captured_async, reports_absent_resource};
#[cfg(unix)]
use std::fs;
use std::{
    collections::BTreeMap,
    path::PathBuf,
    process::Command,
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

static NEXT_DOCKER_RUN_ID: AtomicU64 = AtomicU64::new(1);

fn assert_exact_docker_resource_absent(target: &str, is_image: bool) {
    let kind = if is_image { "image" } else { "container" };
    let inspected = Command::new("docker")
        .args([kind, "inspect", target])
        .output()
        .expect("inspect exact Docker resource");
    assert!(
        !inspected.status.success()
            && (inspected.stdout.is_empty() || inspected.stdout == b"[]\n")
            && reports_absent_resource(&inspected.stderr, target, is_image),
        "exact Docker {kind} absence was not established"
    );
}

#[test]
fn cancelled_cleanup_fence_times_out_as_typed_uncertainty() {
    let fence =
        DockerCommandCleanupFence::new("unsettled-container".to_owned(), EvalExecutionPhase::Agent);
    assert!(matches!(fence.wait(Duration::from_millis(1)),
            Err(EvalExecutionError::TerminalUncertainty { phase: EvalExecutionPhase::Agent,
                container, .. }) if container == "unsettled-container"));
    fence.complete(Err(EvalExecutionError::ContainerTeardown {
        container: "unsettled-container".to_owned(),
        reason: "verified remote absence unavailable".to_owned(),
    }));
    assert!(matches!(fence.wait(Duration::from_millis(1)),
            Err(EvalExecutionError::ContainerTeardown { container, .. })
            if container == "unsettled-container"));
}

#[test]
#[ignore = "requires Docker, a pinned Alpine AMD64 fixture and host-visible AIPERF_D1_PROOF_ROOT"]
fn cancelled_real_docker_child_cleanup_survives_immediate_tokio_shutdown() {
    struct Container(String);
    impl Drop for Container {
        fn drop(&mut self) {
            let _ = Command::new("docker")
                .args(["rm", "--force", "--volumes", &self.0])
                .output();
        }
    }

    let proof_root = PathBuf::from(
        std::env::var("AIPERF_D1_PROOF_ROOT")
            .expect("set host-visible private AIPERF_D1_PROOF_ROOT"),
    );
    let temporary = tempfile::tempdir_in(&proof_root).expect("private Docker proof mount");
    let ready = temporary.path().join("ready");
    let mount = format!("{}:/proof", temporary.path().display());
    let inspected = Command::new("docker")
        .args([
            "image",
            "inspect",
            "alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc",
            "--format",
            "{{.Id}} {{.Os}}/{{.Architecture}}",
        ])
        .output()
        .expect("inspect pinned native image");
    assert!(inspected.status.success(), "pinned local image required");
    let identity = String::from_utf8(inspected.stdout).expect("image identity UTF-8");
    let (image, platform) = identity.trim().split_once(' ').expect("image platform");
    assert_eq!(platform, "linux/amd64", "refuse emulated Docker proof");
    let container = Container(format!(
        "aiperf-d1-real-shutdown-{}-{}",
        std::process::id(),
        NEXT_DOCKER_RUN_ID.fetch_add(1, Ordering::Relaxed),
    ));
    let created = Command::new("docker")
        .args([
            "create",
            "--name",
            &container.0,
            "--network",
            "none",
            "--read-only",
            "--platform",
            "linux/amd64",
            "--volume",
            &mount,
            image,
            "sleep",
            "1000",
        ])
        .output()
        .expect("create exact mounted task");
    assert!(
        created.status.success(),
        "exact mounted task creation failed"
    );
    let started = Command::new("docker")
        .args(["start", &container.0])
        .output()
        .expect("start exact mounted task");
    assert!(started.status.success(), "exact mounted task start failed");
    let mut cleanup = None;
    let clock = RealClock::new();
    let secrets = BTreeMap::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("temporary Tokio runtime");
    runtime.block_on(async {
            let mut command = Box::pin(docker_exec_captured_async(
                clock.clone(),
                &container.0,
                vec![
                    "exec".to_owned(), container.0.clone(), "sh".to_owned(), "-lc".to_owned(),
                    "printf ready > /proof/ready; sleep 1000".to_owned(),
                ],
                EvalExecutionPhase::Agent,
                Some(Duration::from_secs(15)),
                &secrets,
                &mut cleanup,
            ));
            tokio::select! {
                biased;
                result = &mut command => panic!("real Docker child finished before cancellation: {result:?}"),
                () = async {
                    loop {
                        if ready.exists() {
                            break;
                        }
                        tokio::task::yield_now().await;
                    }
                } => {}
                () = clock.clone().sleep(10_000_000_000) => panic!("real Docker command did not signal readiness"),
            }
            drop(command);
        });
    drop(runtime);
    cleanup
        .take()
        .expect("real pending Tokio child installed OS-owned fence")
        .wait(Duration::from_secs(12))
        .expect("real Docker client killed and exact remote container removed after shutdown");
    assert_exact_docker_resource_absent(&container.0, false);
    println!(
        "real Tokio child cancelled, runtime shut down, exact container absent={}",
        container.0
    );
}

#[tokio::test]
#[ignore = "requires a local Docker daemon and pinned Alpine AMD64 fixture"]
async fn async_captured_exec_overlaps_two_exact_containers_and_fences_timeout() {
    struct Containers(Vec<String>);
    impl Drop for Containers {
        fn drop(&mut self) {
            for container in &self.0 {
                let _ = Command::new("docker")
                    .args(["rm", "--force", "--volumes", container])
                    .status();
            }
        }
    }

    let image = Command::new("docker")
        .args([
            "image",
            "inspect",
            "alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc",
            "--format",
            "{{.Id}} {{.Os}}/{{.Architecture}}",
        ])
        .output()
        .expect("inspect pinned Alpine image");
    assert!(
        image.status.success(),
        "pinned Alpine image required locally"
    );
    let inspected = String::from_utf8(image.stdout).expect("image identity UTF-8");
    let (image_id, platform) = inspected
        .trim()
        .split_once(' ')
        .expect("image ID and platform");
    assert_eq!(platform, "linux/amd64", "refuse emulated Docker proof");
    let suffix = NEXT_DOCKER_RUN_ID.fetch_add(1, Ordering::Relaxed);
    let containers = Containers(vec![
        format!("aiperf-d1-async-{}-{suffix}-a", std::process::id()),
        format!("aiperf-d1-async-{}-{suffix}-b", std::process::id()),
    ]);
    for container in &containers.0 {
        let created = Command::new("docker")
            .args([
                "create",
                "--name",
                container,
                "--network",
                "none",
                "--read-only",
                "--platform",
                "linux/amd64",
                image_id,
                "sleep",
                "1000",
            ])
            .status()
            .expect("create pinned-image task container");
        assert!(created.success());
        let started = Command::new("docker")
            .args(["start", container])
            .status()
            .expect("start task container");
        assert!(started.success());
    }
    let clock = RealClock::new();
    let mut cleanup_a = None;
    let mut cleanup_b = None;
    let secrets = BTreeMap::new();
    let args = |container: &str, marker: &str| {
        vec![
            "exec".to_owned(),
            container.to_owned(),
            "sh".to_owned(),
            "-lc".to_owned(),
            format!("sleep 2; printf {marker}"),
        ]
    };
    let started = std::time::Instant::now();
    let (a, b) = tokio::join!(
        docker_exec_captured_async(
            clock.clone(),
            &containers.0[0],
            args(&containers.0[0], "alpha"),
            EvalExecutionPhase::Agent,
            Some(Duration::from_secs(15)),
            &secrets,
            &mut cleanup_a,
        ),
        docker_exec_captured_async(
            clock.clone(),
            &containers.0[1],
            args(&containers.0[1], "beta"),
            EvalExecutionPhase::Agent,
            Some(Duration::from_secs(15)),
            &secrets,
            &mut cleanup_b,
        ),
    );
    let elapsed = started.elapsed();
    assert_eq!(a.expect("first command succeeds").stdout(), b"alpha");
    assert_eq!(b.expect("second command succeeds").stdout(), b"beta");
    assert!(
        elapsed < Duration::from_millis(3900),
        "two 2s commands must overlap: {elapsed:?}"
    );
    assert!(cleanup_a.is_none() && cleanup_b.is_none());

    let timeout = docker_exec_captured_async(
        clock,
        &containers.0[0],
        args(&containers.0[0], "late"),
        EvalExecutionPhase::Agent,
        Some(Duration::from_millis(100)),
        &secrets,
        &mut cleanup_a,
    )
    .await;
    assert_eq!(
        timeout,
        Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Agent,
            timeout: Duration::from_millis(100),
        })
    );
    cleanup_a
        .take()
        .expect("timeout owns cleanup fence")
        .wait(Duration::from_secs(10))
        .expect("remote container removed");
    assert_exact_docker_resource_absent(&containers.0[0], false);

    let cancellation = docker_exec_captured_async(
        RealClock::new(),
        &containers.0[1],
        args(&containers.0[1], "cancelled"),
        EvalExecutionPhase::Agent,
        Some(Duration::from_secs(15)),
        &secrets,
        &mut cleanup_b,
    );
    let cancellation_clock = RealClock::new();
    tokio::select! {
        result = cancellation => panic!("command should not finish before cancellation: {result:?}"),
        () = cancellation_clock.sleep(100_000_000) => {}
    }
    cleanup_b
        .take()
        .expect("dropped future owns cleanup fence")
        .wait(Duration::from_secs(10))
        .expect("remote container removed");
    assert_exact_docker_resource_absent(&containers.0[1], false);
}

#[cfg(unix)]
#[test]
fn captured_exec_failures_terminate_the_remote_openlab_workload() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::",
            stringify!(captured_exec_failures_terminate_the_remote_openlab_workload)
        ),
        &[],
    ) {
        return;
    }
    use std::os::unix::fs::PermissionsExt;
    use std::sync::{Mutex, OnceLock};

    static DOCKER_PATH_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    struct EnvironmentRestore {
        path: Option<std::ffi::OsString>,
        remote_pid: Option<std::ffi::OsString>,
    }

    impl Drop for EnvironmentRestore {
        fn drop(&mut self) {
            // SAFETY: the test holds `DOCKER_PATH_LOCK` until this guard restores its process
            // environment, so no concurrent test can observe the injected Docker command.
            unsafe {
                match self.path.take() {
                    Some(path) => std::env::set_var("PATH", path),
                    None => std::env::remove_var("PATH"),
                }
                match self.remote_pid.take() {
                    Some(remote_pid) => std::env::set_var("AIPERF_TEST_REMOTE_PID", remote_pid),
                    None => std::env::remove_var("AIPERF_TEST_REMOTE_PID"),
                }
            }
        }
    }

    let _path_lock = DOCKER_PATH_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .expect("Docker command path lock is available");
    let temporary = tempfile::tempdir().expect("create injected Docker runtime");
    let remote_pid = temporary.path().join("remote.pid");
    let docker = temporary.path().join("docker");
    fs::write(
        &docker,
        r#"#!/bin/sh
case "$1" in
  exec)
    if [ "$5" = overflow ]; then
      dd if=/dev/zero bs=1048577 count=1 2>/dev/null
    fi
    exec sleep 1000000
    ;;
  rm)
    # Removal kills the exact recorded workload and only then marks the
    # container removed. The pid is identity-pinned by the test's held,
    # unreaped Child, so it cannot name a reused process.
    if [ -s "$AIPERF_TEST_REMOTE_PID" ]; then
      pid=$(cat "$AIPERF_TEST_REMOTE_PID")
      if kill -KILL "$pid" 2>/dev/null; then
        rm -f "$AIPERF_TEST_REMOTE_PID"
      fi
    fi
    ;;
  container)
    # Presence is the removal marker, never kill -0: a killed-but-unreaped
    # workload is a zombie that still answers kill -0.
    if [ "$2" = inspect ] && [ -s "$AIPERF_TEST_REMOTE_PID" ]; then
      exit 0
    fi
    printf 'Error response from daemon: No such container: %s\n' "$3" >&2
    exit 1
    ;;
esac
"#,
    )
    .expect("write injected Docker runtime");
    fs::set_permissions(&docker, fs::Permissions::from_mode(0o755))
        .expect("make injected Docker runtime executable");
    let old_path = std::env::var_os("PATH");
    let old_remote_pid = std::env::var_os("AIPERF_TEST_REMOTE_PID");
    let injected_path = std::env::join_paths(
        std::iter::once(temporary.path().to_path_buf()).chain(
            old_path
                .as_ref()
                .map(std::env::split_paths)
                .into_iter()
                .flatten(),
        ),
    )
    .expect("build injected Docker command path");
    // SAFETY: the test serializes PATH mutation with `DOCKER_PATH_LOCK` and restores both
    // variables via `EnvironmentRestore` before releasing it.
    unsafe {
        std::env::set_var("PATH", injected_path);
        std::env::set_var("AIPERF_TEST_REMOTE_PID", &remote_pid);
    }
    let _environment = EnvironmentRestore {
        path: old_path,
        remote_pid: old_remote_pid,
    };

    // The test starts and HOLDS the injected workload itself: its numeric pid
    // is identity-pinned by the held, unreaped Child (it cannot be reused
    // while held), so the fixture's rm kill always names this exact process.
    // No liveness check is used anywhere: a killed-but-unreaped workload is a
    // zombie that still answers kill -0, so the fixture models presence with
    // its removal marker and the test proves termination by reaping the
    // held child.
    struct WorkloadGuard(std::process::Child);
    impl WorkloadGuard {
        fn terminated_by_removal(&mut self) -> bool {
            for _ in 0..2000 {
                if let Ok(Some(_)) = self.0.try_wait() {
                    return true;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            false
        }
    }
    impl Drop for WorkloadGuard {
        fn drop(&mut self) {
            // Owned-handle kill and reap: safe on every path including panic,
            // and never signals a numeric pid after a reap.
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let mut guard = WorkloadGuard(
        Command::new("sleep")
            .arg("1000000")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn injected remote workload"),
    );
    fs::write(&remote_pid, format!("{}\n", guard.0.id()))
        .expect("record the injected remote workload pid");
    assert!(
        matches!(guard.0.try_wait(), Ok(None)),
        "injected remote workload is running before the timed exec"
    );

    let result = docker_exec_captured(
        aiperf_core::clock::RealClock::new(),
        "task-container",
        vec![
            "exec".to_owned(),
            "task-container".to_owned(),
            "/bin/sh".to_owned(),
            "-lc".to_owned(),
            "sleep infinity".to_owned(),
        ],
        EvalExecutionPhase::Agent,
        Some(Duration::from_millis(100)),
        &BTreeMap::new(),
        None,
    );
    // Reap the held workload and require that the timed-out exec's removal
    // terminated it. Without the fixture's rm kill this stays running and
    // fails here; without the rm marker removal the inspect arm reports the
    // container present and production returns ContainerTeardown instead of
    // the Timeout asserted below.
    let terminated = guard.terminated_by_removal();

    assert_eq!(
        result,
        Err(EvalExecutionError::Timeout {
            phase: EvalExecutionPhase::Agent,
            timeout: Duration::from_millis(100),
        })
    );
    assert!(
        terminated,
        "a timed-out captured Docker command must terminate its remote workload"
    );

    let mut guard = WorkloadGuard(
        Command::new("sleep")
            .arg("1000000")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn overflow remote workload"),
    );
    fs::write(&remote_pid, format!("{}\n", guard.0.id())).expect("record overflow workload pid");
    assert!(matches!(guard.0.try_wait(), Ok(None)));
    let result = docker_exec_captured(
        aiperf_core::clock::RealClock::new(),
        "task-container",
        vec![
            "exec".to_owned(),
            "task-container".to_owned(),
            "/bin/sh".to_owned(),
            "-lc".to_owned(),
            "overflow".to_owned(),
        ],
        EvalExecutionPhase::Agent,
        None,
        &BTreeMap::new(),
        None,
    );
    let terminated = guard.terminated_by_removal();
    assert!(
        matches!(
            &result,
            Err(EvalExecutionError::ProcessFailure(message))
                if message.contains("docker command output exceeds the maximum size")
        ),
        "overflow must fail the captured exec: {result:?}"
    );
    assert!(
        terminated,
        "captured-output overflow must terminate the remote workload"
    );
}
