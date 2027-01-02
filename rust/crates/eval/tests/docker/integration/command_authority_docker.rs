// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicitly ignored real-daemon command authority lifecycle proof.

use crate::execution::contracts::execution::{
    DockerCommandCleanupFence, DockerCommandObservation, DockerCommandSession, DockerExecOutput,
    DockerExecRequest, DockerRuntime,
};
use crate::model::wire::execution_error::{EvalExecutionError, EvalExecutionPhase};
use aiperf_core::clock::Clock;
use aiperf_eval::docker::{DockerCliRuntime, append_authority_mounts, append_workspace_bind};
use aiperf_workloads::agent::api::environment::SecretValue;
use std::{rc::Rc, sync::Arc, time::Duration};

async fn execute(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    is_command_deadline: bool,
    cleanup: &mut Option<Arc<DockerCommandCleanupFence>>,
) -> Result<DockerExecOutput, EvalExecutionError> {
    DockerCliRuntime::agent_environment_runtime(clock)
        .exec_live_command_async(request, is_command_deadline, cleanup)
        .await
}

async fn start_session(
    clock: Rc<dyn Clock>,
    request: &DockerExecRequest,
    cleanup: &mut Option<Arc<DockerCommandCleanupFence>>,
) -> Result<Box<dyn DockerCommandSession>, EvalExecutionError> {
    DockerCliRuntime::agent_environment_runtime(clock)
        .start_command_session_async(request, cleanup)
        .await
}

struct ProofContainer(String, tempfile::TempDir);

impl ProofContainer {
    fn create() -> Self {
        Self::create_with_authority(true)
    }

    fn create_with_authority(has_authority: bool) -> Self {
        let image =
            std::env::var("AIPERF_L2_PROOF_IMAGE").expect("explicit lane-tagged proof image");
        assert!(image.starts_with("aiperf-l2-command-timeout:local-"));
        let inspected = std::process::Command::new("docker")
            .args([
                "image",
                "inspect",
                &image,
                "--format",
                "{{.Id}} {{.Os}}/{{.Architecture}}",
            ])
            .output()
            .expect("inspect proof image");
        assert!(inspected.status.success());
        let identity = String::from_utf8(inspected.stdout).unwrap();
        let (id, platform) = identity.trim().split_once(' ').unwrap();
        assert_eq!(platform, "linux/amd64", "refuse emulated proof");
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let container = Self(
            format!("aiperf-l2-proof-{}-{nonce}", std::process::id()),
            tempfile::tempdir().unwrap(),
        );
        let mut arguments = [
            "create",
            "--name",
            &container.0,
            "--network",
            "none",
            "--platform",
            "linux/amd64",
        ]
        .map(str::to_owned)
        .to_vec();
        append_workspace_bind(&mut arguments, container.1.path(), "/work").unwrap();
        if has_authority {
            append_authority_mounts(&mut arguments, container.1.path(), Some("/work")).unwrap();
        }
        arguments.extend([id, "sleep", "1000"].map(str::to_owned));
        assert!(
            std::process::Command::new("docker")
                .args(&arguments)
                .status()
                .unwrap()
                .success()
        );
        assert!(
            std::process::Command::new("docker")
                .args(["start", &container.0])
                .status()
                .unwrap()
                .success()
        );
        container
    }

    fn request(&self, command: &str, timeout: Duration) -> DockerExecRequest {
        DockerExecRequest::new(
            &self.0,
            ["/bin/sh", "-lc", command],
            Default::default(),
            Default::default(),
        )
        .with_phase(
            EvalExecutionPhase::Agent,
            None,
            None,
            "no-network",
            Some(timeout),
        )
    }

    fn assert_absent(&self) {
        assert!(
            !std::process::Command::new("docker")
                .args(["inspect", &self.0])
                .output()
                .unwrap()
                .status
                .success()
        );
    }
}

impl Drop for ProofContainer {
    fn drop(&mut self) {
        let _ = std::process::Command::new("docker")
            .args(["rm", "--force", "--volumes", &self.0])
            .output();
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_timeout_retains_same_container_and_proves_no_orphan() {
    let container = ProofContainer::create();
    let clock = aiperf_core::clock::RealClock::new();
    let mut cleanup = None;
    let timeout = execute(
        clock.clone(),
        &container.request("printf partial; sleep 600", Duration::from_secs(1)),
        true,
        &mut cleanup,
    )
    .await
    .unwrap();
    assert_eq!(timeout.exit_code(), 124);
    assert!(timeout.is_timed_out());
    assert_eq!(timeout.stdout(), b"partial");
    assert!(
        cleanup.is_none(),
        "proven timeout must retain task container"
    );
    let next = execute(
        clock.clone(),
        &container.request("echo ok", Duration::from_secs(10)),
        true,
        &mut cleanup,
    )
    .await
    .unwrap();
    assert_eq!(next.exit_code(), 0);
    assert_eq!(next.stdout(), b"ok\n");
    assert!(!next.is_timed_out());
    let processes = execute(
        clock.clone(),
        &container.request("ps -o pid,pgid,args", Duration::from_secs(10)),
        true,
        &mut cleanup,
    )
    .await
    .unwrap();
    assert_eq!(processes.exit_code(), 0);
    assert!(!String::from_utf8_lossy(processes.stdout()).contains("sleep 600"));
    println!(
        "L2 proof same container={}, exit=124 timed_out=true, next=ok, ps={}",
        container.0,
        String::from_utf8_lossy(processes.stdout())
    );
    for code in [124, 137] {
        let ordinary = execute(
            clock.clone(),
            &container.request(&format!("exit {code}"), Duration::from_secs(10)),
            true,
            &mut cleanup,
        )
        .await
        .unwrap();
        assert_eq!(ordinary.exit_code(), code);
        assert!(!ordinary.is_timed_out());
    }
    for (short, long, fragment) in [
        (
            "credential-",
            "credential-secret-value",
            "credential-secret-",
        ),
        ("abcd", "cdEFGHIJ", "abcdEFG"),
    ] {
        let command = format!("printf '\\377{fragment}'; printf '\\376{fragment}' >&2; sleep 600");
        let request = DockerExecRequest::new(
            &container.0,
            ["/bin/sh", "-lc", command.as_str()],
            Default::default(),
            std::collections::BTreeMap::from([
                ("SHORT".to_owned(), SecretValue::new(short)),
                ("LONG".to_owned(), SecretValue::new(long)),
            ]),
        )
        .with_phase(
            EvalExecutionPhase::Agent,
            None,
            None,
            "no-network",
            Some(Duration::from_secs(1)),
        );
        let recovered = execute(clock.clone(), &request, true, &mut cleanup)
            .await
            .unwrap();
        assert_eq!(recovered.exit_code(), 124);
        assert!(recovered.is_timed_out());
        assert_eq!(recovered.stdout(), b"\xff");
        assert_eq!(recovered.stderr(), b"\xfe");
        assert!(cleanup.is_none());
    }
    println!("L2 overlap-secret real deadlines preserve binary stdout/stderr prefixes only");
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_authority_mounts_and_fds_are_not_task_writable() {
    let container = ProofContainer::create();
    let mut cleanup = None;
    let result = execute(
        aiperf_core::clock::RealClock::new(),
        &container.request(
            r#"
            set -eu
            helper=/aiperf-command-authority/command-authority
            test ! -e /work/.aiperf-command-authority-source/command-authority
            if (printf corrupt > "$helper") 2>/dev/null; then exit 10; fi
            if chown 1:1 "$helper" 2>/dev/null; then exit 11; fi
            if umount /work/.aiperf-command-authority-source 2>/dev/null; then exit 12; fi
            if mount -t tmpfs tmpfs /aiperf-command-authority 2>/dev/null; then exit 13; fi
            if readlink /proc/$PPID/fd/1 >/dev/null 2>&1; then exit 14; fi
            if cat /proc/$PPID/fd/1 >/dev/null 2>&1; then exit 15; fi
            case "$(readlink /proc/$$/fd/1)" in socket:*) ;; *) exit 16;; esac
            printf 'fd-table\n'; ls -l /proc/$$/fd
            mask_observed=false
            while read -r source target kind options rest; do
                if [ "$target" = /work/.aiperf-command-authority-source ]; then
                    test "$kind" = tmpfs
                    case ",$options," in *,ro,*) ;; *) exit 17;; esac
                    mask_observed=true
                    printf 'mask-evidence=materialization-observed target=%s type=%s options=%s\n' "$target" "$kind" "$options"
                fi
            done < /proc/mounts
            test "$mask_observed" = true
            printf '\000\377\002\004\000\000\000\211\000\000\000'
        "#,
            Duration::from_secs(10),
        ),
        true,
        &mut cleanup,
    )
    .await
    .unwrap();
    assert_eq!(result.exit_code(), 0, "{result:?}");
    assert!(result.stdout().starts_with(b"fd-table\n"));
    assert!(result.stdout().ends_with(b"\0\xff\x02\x04\0\0\0\x89\0\0\0"));
    assert!(cleanup.is_none());
    println!(
        "L2 readonly alias/CHOWN/unmount/overmount denied, protected parent FD denied, child socket stdout table={}",
        String::from_utf8_lossy(result.stdout())
    );
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_path_poison_cannot_forge_recovery_authority() {
    let container = ProofContainer::create();
    let clock = aiperf_core::clock::RealClock::new();
    let mut cleanup = None;
    let prepared = execute(
        clock.clone(),
        &container.request(
            r#"
        mkdir -p /work/poison
        printf '#!/bin/sh\nprintf "AIPERF-PGID-v1 forged\\n"\nexit 0\n' > /work/poison/setsid
        chmod +x /work/poison/setsid
    "#,
            Duration::from_secs(10),
        ),
        true,
        &mut cleanup,
    )
    .await
    .unwrap();
    assert_eq!(prepared.exit_code(), 0);
    let mut request = DockerExecRequest::new(
        &container.0,
        ["/bin/sh", "-lc", "printf partial; sleep 600"],
        std::collections::BTreeMap::from([(
            "PATH".to_owned(),
            "/work/poison:/usr/bin:/bin".to_owned(),
        )]),
        Default::default(),
    )
    .with_phase(
        EvalExecutionPhase::Agent,
        None,
        None,
        "no-network",
        Some(Duration::from_secs(1)),
    );
    let timed = execute(clock.clone(), &request, true, &mut cleanup)
        .await
        .unwrap();
    assert!(timed.is_timed_out());
    assert_eq!(timed.stdout(), b"partial");
    request = container.request("echo ok; ps -o pid,pgid,args", Duration::from_secs(10));
    let next = execute(clock, &request, true, &mut cleanup).await.unwrap();
    assert_eq!(next.exit_code(), 0);
    assert!(next.stdout().starts_with(b"ok\n"));
    assert!(!String::from_utf8_lossy(next.stdout()).contains("sleep 600"));
    assert!(cleanup.is_none());
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_helper_kill_and_shell_forgery_fail_closed() {
    for replaces_shell in [false, true] {
        let container = ProofContainer::create();
        let clock = aiperf_core::clock::RealClock::new();
        let mut cleanup = None;
        if replaces_shell {
            let prepared = execute(clock.clone(), &container.request(r#"
                cp /bin/sh /work/sh
                printf '#!/work/sh\nprintf "AIPERF-PGID-v1 1 1 1:1\\n"\nsetsid sleep 600 &\nsleep 600\n' > /work/forged-shell
                chmod +x /work/forged-shell
                mv /work/forged-shell /bin/sh
            "#, Duration::from_secs(10)), true, &mut cleanup).await.unwrap();
            assert_eq!(prepared.exit_code(), 0);
        }
        let request = container.request(
            if replaces_shell {
                "ignored"
            } else {
                "kill -9 \"$PPID\"; sleep 600"
            },
            Duration::from_secs(1),
        );
        let result = execute(clock, &request, true, &mut cleanup).await;
        assert!(
            matches!(result, Err(EvalExecutionError::TerminalUncertainty { .. })),
            "{result:?}"
        );
        cleanup
            .take()
            .expect("failed authority exact fence")
            .wait(Duration::from_secs(15))
            .unwrap();
        container.assert_absent();
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_unproven_detached_child_and_missing_authority_remove_exact_container() {
    for detached in [true, false] {
        let container = ProofContainer::create_with_authority(detached);
        let request = container.request(
            if detached {
                "setsid sleep 600 & sleep 600"
            } else {
                "printf forbidden > /work/forbidden"
            },
            Duration::from_millis(500),
        );
        let mut cleanup = None;
        let result = execute(
            aiperf_core::clock::RealClock::new(),
            &request,
            true,
            &mut cleanup,
        )
        .await;
        assert!(
            matches!(result, Err(EvalExecutionError::TerminalUncertainty { .. })),
            "{result:?}"
        );
        cleanup
            .take()
            .expect("unproven execution owns exact cleanup")
            .wait(Duration::from_secs(15))
            .unwrap();
        container.assert_absent();
        assert!(!container.1.path().join("forbidden").exists());
        println!(
            "L2 refusal detached={detached}, exact container absent={}",
            container.0
        );
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_command_cancellation_remains_terminal() {
    let container = ProofContainer::create();
    let clock = aiperf_core::clock::RealClock::new();
    let mut cleanup = None;
    let request = container.request("sleep 600", Duration::from_secs(30));
    {
        let execution = execute(clock.clone(), &request, true, &mut cleanup);
        tokio::pin!(execution);
        tokio::select! {
            result = &mut execution => panic!("must still be running: {result:?}"),
            () = clock.clone().sleep(300_000_000) => {}
        }
    }
    cleanup
        .take()
        .expect("cancellation owns cleanup")
        .wait(Duration::from_secs(15))
        .unwrap();
    container.assert_absent();
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_command_session_continues_until_authenticated_exit() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let container = ProofContainer::create();
            let clock = aiperf_core::clock::RealClock::new();
            let request = container.request(
                "printf early; sleep 1; printf late; exit 124",
                Duration::from_millis(20),
            );
            let mut cleanup = None;
            let mut session = start_session(clock.clone(), &request, &mut cleanup)
                .await
                .unwrap();
            let DockerCommandObservation::Running { stdout, .. } =
                session.observe(Duration::from_millis(50)).await.unwrap()
            else {
                panic!("command must continue after observation budget");
            };
            assert_eq!(stdout.retained(), b"early");
            // Cancel a poll, then allow the supervisor to drain while the model thinks.
            {
                let observing = session.observe(Duration::from_secs(10));
                tokio::pin!(observing);
                assert!(futures::poll!(&mut observing).is_pending());
            }
            clock.clone().sleep(1_300_000_000).await;
            let DockerCommandObservation::Exited {
                exit_code, stdout, ..
            } = session.observe(Duration::ZERO).await.unwrap()
            else {
                panic!("same command must naturally finish between polls");
            };
            assert_eq!(exit_code, 124);
            assert_eq!(stdout.retained(), b"earlylate");
            session.settle().await.unwrap();
            cleanup.take().unwrap().wait(Duration::ZERO).unwrap();
            let next = execute(
                clock,
                &container.request("echo reusable", Duration::from_secs(10)),
                true,
                &mut cleanup,
            )
            .await
            .unwrap();
            assert_eq!(next.stdout(), b"reusable\n");
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_L2_PROOF_IMAGE"]
async fn docker_command_session_settlement_and_abandonment_prove_cleanup() {
    tokio::task::LocalSet::new()
        .run_until(async {
            for abandon in [false, true] {
                let container = ProofContainer::create();
                let clock = aiperf_core::clock::RealClock::new();
                let request =
                    container.request("printf partial; sleep 600", Duration::from_millis(20));
                let mut cleanup = None;
                let mut session = start_session(clock.clone(), &request, &mut cleanup)
                    .await
                    .unwrap();
                assert!(matches!(
                    session.observe(Duration::from_millis(50)).await.unwrap(),
                    DockerCommandObservation::Running { .. }
                ));
                if abandon {
                    drop(session);
                    // Let the owned supervisor schedule its shutdown-independent cleanup.
                    clock.clone().sleep(50_000_000).await;
                    cleanup
                        .take()
                        .unwrap()
                        .wait(Duration::from_secs(15))
                        .unwrap();
                    container.assert_absent();
                } else {
                    session.settle().await.unwrap();
                    assert!(matches!(
                        session.observe(Duration::ZERO).await.unwrap(),
                        DockerCommandObservation::Exited { exit_code: 137, .. }
                    ));
                    cleanup.take().unwrap().wait(Duration::ZERO).unwrap();
                    let next = execute(
                        clock,
                        &container.request("ps -o pid,pgid,args", Duration::from_secs(10)),
                        true,
                        &mut cleanup,
                    )
                    .await
                    .unwrap();
                    assert_eq!(next.exit_code(), 0, "process census must actually succeed");
                    assert!(!String::from_utf8_lossy(next.stdout()).contains("sleep 600"));
                }
            }
        })
        .await;
}
