// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real-daemon environment command, cleanup, staging and ownership proofs.
use crate::execution::Deadline;
use crate::model::wire::execution_error::EvalExecutionPhase;
use aiperf_core::clock::Clock;
use aiperf_core::model::agent::tool::ToolCall;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_eval::docker::{DockerAgentEnvironmentFactory, DockerAgentEnvironmentFactoryConfig};
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::environment::EnvironmentReaper;
use aiperf_workloads::agent::api::environment::{
    AgentEnvironmentFactory, EnvLabel, EnvironmentError, EnvironmentOpenContext,
    ResolvedEnvironmentSpec,
};
use aiperf_workloads::agent::api::tool::ToolCallContext;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use bytes::Bytes;
use std::{rc::Rc, time::Duration};

/// Returns the lane-tagged proof image's frozen ID, refusing emulated or
/// foreign platforms (the staged authority is a host-arch static ELF).
fn proof_image_id() -> String {
    let image = std::env::var("AIPERF_S5A_PROOF_IMAGE").expect("explicit proof image");
    assert!(image.starts_with("aiperf-s5a-environment:local-"));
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
    let expected = match std::env::consts::ARCH {
        "x86_64" => "linux/amd64",
        "aarch64" => "linux/arm64",
        other => panic!("unsupported proof host arch {other}"),
    };
    assert_eq!(platform, expected, "refuse emulated proof");
    id.to_owned()
}

fn lane_config(worker_id: &str) -> DockerAgentEnvironmentFactoryConfig {
    DockerAgentEnvironmentFactoryConfig {
        worker_id: worker_id.to_owned(),
        open_timeout: Duration::from_secs(120),
        close_timeout: Duration::from_secs(60),
        observation_bytes: 10_000,
    }
}

fn nonce(tag: &str) -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    format!("s5a-{tag}-{}-{nanos}", std::process::id())
}

fn spec(image: String, workspace: &std::path::Path) -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image,
        workdir: "/testbed".to_owned(),
        environment: Default::default(),
        secret_environment: Default::default(),
        network_lease: "none".to_owned(),
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: Some((workspace.to_path_buf(), "/testbed".to_owned())),
    }
}

async fn dispatch(
    dispatcher: &Rc<dyn ToolDispatcher>,
    id: &str,
    command: &str,
    timeout: Duration,
    stop: &CancelLatch,
) -> aiperf_core::model::agent::tool::ToolOutcome {
    let call = ToolCall {
        call_id: aiperf_core::model::exchange::wire::ToolCallId::new(id).expect("valid call id"),
        name: crate::execution::environment::sandbox_commands::TERMINAL_BASH_TOOL.to_owned(),
        args: Bytes::from(serde_json::json!({ "command": command }).to_string()),
    };
    dispatcher
        .dispatch(
            &call,
            &ToolCallContext {
                max_parallel_tool_calls:
                    aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL,
                planned_seq: None,
                stop,
                timeout_ns: Some(timeout.as_nanos().min(u64::MAX as u128) as u64),
            },
        )
        .await
}

fn container_absent(container: &str) -> bool {
    !std::process::Command::new("docker")
        .args(["inspect", container])
        .output()
        .unwrap()
        .status
        .success()
}

fn container_id(container: &str) -> String {
    let inspected = std::process::Command::new("docker")
        .args(["inspect", "--format", "{{.Id}}", container])
        .output()
        .unwrap();
    assert!(inspected.status.success(), "inspect {container}");
    String::from_utf8(inspected.stdout)
        .unwrap()
        .trim()
        .to_owned()
}

/// Claim 1: `sleep 600` with a 1 s limit returns TimedOut (exit 124,
/// is_timed_out) and the next command runs in the same container.
/// Claim 2: an authored `exit 124` is Exited{124}, not TimedOut.
/// Claim 4 (positive half, real build): the factory constructs over the
/// real CLI provider because the compiled-in authority is present.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_S5A_PROOF_IMAGE"]
async fn timeout_observation_same_container_and_authored_124() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let label = EnvLabel::new(nonce("claim12-run")).unwrap();
            let reaper = EnvironmentReaper::new(clock.clone(), 16, 30_000_000_000);
            let factory = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                .expect("real build carries the command authority");
            let image = proof_image_id();
            let workspace = tempfile::tempdir().unwrap();
            // The caller starts the agent budget before the environment
            // opens; every command timeout below is strictly earlier than
            // the remaining budget, so the command deadline is the
            // recoverable one.
            let budget = Deadline::from_phase_timeout(
                clock.clone(),
                EvalExecutionPhase::Agent,
                Duration::from_secs(3600),
            );
            let guard = factory
                .open_with_agent_deadline(
                    &spec(image, workspace.path()),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                    budget,
                )
                .await
                .unwrap_or_else(|error| panic!("open environment: {error}"));
            let dispatcher = guard
                .environment()
                .tool_dispatcher()
                .expect("docker environment dispatches tools");
            assert!(dispatcher.supports("bash"));
            let stop = CancelLatch::new();

            let marker = dispatch(
                &dispatcher,
                "m",
                "touch /testbed/s5a-marker",
                Duration::from_secs(10),
                &stop,
            )
            .await;
            assert_eq!(marker.termination, ToolTermination::Exited { code: 0 });

            let timed = dispatch(
                &dispatcher,
                "t",
                "printf partial; sleep 600",
                Duration::from_secs(1),
                &stop,
            )
            .await;
            assert!(
                matches!(
                    timed.termination,
                    ToolTermination::TimedOut {
                        after_ns: 1_000_000_000
                    }
                ),
                "recovered deadline is a TimedOut observation: {:?}",
                timed.termination
            );
            assert_eq!(timed.output.as_ref(), b"partial");

            // The container survived: the next command observes the marker.
            let next = dispatch(
                &dispatcher,
                "n",
                "cat /testbed/s5a-marker && echo ok",
                Duration::from_secs(10),
                &stop,
            )
            .await;
            assert_eq!(next.termination, ToolTermination::Exited { code: 0 });
            assert_eq!(next.output.as_ref(), b"ok\n");

            // Authored exit 124/137 are ordinary exits, never TimedOut.
            for code in [124, 137] {
                let authored = dispatch(
                    &dispatcher,
                    "a",
                    &format!("exit {code}"),
                    Duration::from_secs(10),
                    &stop,
                )
                .await;
                assert_eq!(authored.termination, ToolTermination::Exited { code });
            }

            guard.close().await.expect("close");
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
            assert_eq!(
                factory.sweep(&label).await.expect("sweep"),
                0,
                "close left no orphan"
            );
        })
        .await;
}

/// Claim: native `bash` and `str_replace_editor` calls stage
/// their payloads by file handoff, so payloads past the kernel's argv
/// limits — a command longer than the 128 KiB per-word limit — run whole over
/// the real Docker path. The proof image needs `python3` on the
/// login-shell PATH for the editor leg (any SWE task image; the editor
/// program has always required it).
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_S5A_PROOF_IMAGE"]
async fn staged_payloads_past_the_removed_argv_bounds_run_whole() {
    tokio::task::LocalSet::new()
            .run_until(async {
                let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
                let label = EnvLabel::new(nonce("staging-run")).unwrap();
                let reaper = EnvironmentReaper::new(clock.clone(), 16, 30_000_000_000);
                let factory = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                    .expect("real build carries the command authority");
                let workspace = tempfile::tempdir().unwrap();
                let guard = factory
                    .open_with_agent_deadline(
                        &spec(proof_image_id(), workspace.path()),
                        EnvironmentOpenContext {
                            reaper: &reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        Deadline::from_phase_timeout(
                            clock.clone(),
                            EvalExecutionPhase::Agent,
                            Duration::from_secs(3600),
                        ),
                    )
                    .await
                    .unwrap_or_else(|error| panic!("open environment: {error}"));
                let dispatcher = guard
                    .environment()
                    .tool_dispatcher()
                    .expect("docker environment dispatches tools");
                let stop = CancelLatch::new();

                // A 200 KiB command — past the kernel's per-argument 128 KiB
                // limit — a real command text with a long trailing comment.
                // The command also hashes its own staged slot: the
                // in-container digest must equal the host's digest of the
                // exact payload bytes, proving the handoff's content, not
                // just its execution. The slot is per-invocation, not the
                // retired fixed path: the dispatcher names it
                // `{STAGED_PAYLOAD_PATH}-{generation}`, and this is the first
                // command of a fresh environment, so its generation is 1.
                let big_command = format!(
                    "printf 'staged-ok\\n'; sha256sum {}-1 | cut -d' ' -f1 # {}",
                    crate::execution::environment::sandbox_commands::STAGED_PAYLOAD_PATH,
                    "x".repeat(200 * 1024)
                );
                use sha2::Digest as _;
                let staged_hex = format!("{:x}", sha2::Sha256::digest(big_command.as_bytes()));
                let call = ToolCall {
                    call_id: aiperf_core::model::exchange::wire::ToolCallId::new("big").expect("valid call id"),
                    name: "bash".to_owned(),
                    args: Bytes::from(serde_json::json!({ "command": big_command }).to_string()),
                };
                let outcome = dispatcher
                    .dispatch(
                        &call,
                        &ToolCallContext {
 max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL, planned_seq: None, stop: &stop,
                        timeout_ns: Some(30_000_000_000), },
                    )
                    .await;
                assert_eq!(outcome.termination, ToolTermination::Exited { code: 0 });
                let stdout = String::from_utf8_lossy(&outcome.output).into_owned();
                assert!(
                    stdout.starts_with("staged-ok\n"),
                    "the command ran: {stdout:?}"
                );
                assert!(
                    stdout.trim_end().ends_with(&staged_hex),
                    "the in-container sha256 of the staged slot matches the host's digest of the payload: {stdout:?} vs {staged_hex}"
                );

                // 96 KiB of editor file text — double the removed 48 KiB
                // hex-encoded argv bound.
                let file_text = "y".repeat(96 * 1024);
                let edit = ToolCall {
                    call_id: aiperf_core::model::exchange::wire::ToolCallId::new("edit").expect("valid call id"),
                    name: "str_replace_editor".to_owned(),
                    args: Bytes::from(
                        serde_json::json!({
                            "command": "create",
                            "path": "/testbed/big.txt",
                            "file_text": file_text,
                        })
                        .to_string(),
                    ),
                };
                let outcome = dispatcher
                    .dispatch(
                        &edit,
                        &ToolCallContext {
 max_parallel_tool_calls: aiperf_core::model::agent::limits::ParallelToolCallLimit::SERIAL, planned_seq: None, stop: &stop,
                        timeout_ns: Some(30_000_000_000), },
                    )
                    .await;
                assert_eq!(outcome.termination, ToolTermination::Exited { code: 0 });
                assert_eq!(
                    outcome.output.as_ref(),
                    b"Created /testbed/big.txt
"
                );

                let check = dispatch(
                    &dispatcher,
                    "check",
                    "wc -c < /testbed/big.txt",
                    Duration::from_secs(10),
                    &stop,
                )
                .await;
                assert_eq!(check.termination, ToolTermination::Exited { code: 0 });
                assert_eq!(check.output.as_ref(), b"98304\n");

                guard.close().await.expect("close");
                reaper.drain().await;
                assert_eq!(reaper.leaked_environments(), 0);
                assert_eq!(factory.sweep(&label).await.expect("sweep"), 0);
            })
            .await;
}

/// Claim 3: a dropped AgentEnvironmentGuard reaps its container through
/// the reaper (no close call, no sweep).
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_S5A_PROOF_IMAGE"]
async fn dropped_guard_reaps_container_through_reaper() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let label = EnvLabel::new(nonce("claim3-run")).unwrap();
            let reaper = EnvironmentReaper::new(clock.clone(), 16, 30_000_000_000);
            let factory = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                .expect("real build carries the command authority");
            let image = proof_image_id();
            let workspace = tempfile::tempdir().unwrap();
            let guard = factory
                .open(
                    &spec(image, workspace.path()),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                )
                .await
                .unwrap_or_else(|error| panic!("open environment: {error}"));
            // The first environment opened by a fresh factory takes
            // sequence 1; the name is asserted only to prove the exact
            // container is gone afterwards.
            let container = format!("aiperf-agent-env-{}-{label}-w0-1", label.as_str().len());
            assert!(!container_absent(&container), "container exists after open");
            drop(guard);
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
            assert!(
                container_absent(&container),
                "the reaper removed the dropped guard's container"
            );
            assert_eq!(
                factory.sweep(&label).await.expect("sweep"),
                0,
                "the reaper left no orphan"
            );
        })
        .await;
}

/// The run-label sweep is the orphan backstop behind the reaper's bounded
/// queue: an out-of-band labelled container is found and removed.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_S5A_PROOF_IMAGE"]
async fn run_label_sweep_removes_orphans() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let label = EnvLabel::new(nonce("sweep-run")).unwrap();
            let factory = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                .expect("real build carries the command authority");
            let image = proof_image_id();
            let orphan = format!("aiperf-agent-env-orphan-{}", std::process::id());
            let created = std::process::Command::new("docker")
                .args([
                    "create",
                    "--name",
                    &orphan,
                    "--label",
                    &format!("aiperf.agent.environment.run={label}"),
                    &image,
                ])
                .output()
                .unwrap();
            assert!(created.status.success(), "create orphan: {created:?}");
            assert_eq!(factory.sweep(&label).await.expect("sweep"), 1);
            assert!(container_absent(&orphan), "sweep removed the orphan");
            assert_eq!(factory.sweep(&label).await.expect("sweep"), 0);
        })
        .await;
}

/// Ownership correction: a create conflict with a FOREIGN container (no
/// run label) refuses the open and never deletes the incumbent.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_S5A_PROOF_IMAGE"]
async fn foreign_name_collision_refuses_without_deleting() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let label = EnvLabel::new(nonce("foreign-run")).unwrap();
            let reaper = EnvironmentReaper::new(clock.clone(), 16, 30_000_000_000);
            let factory = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                .expect("real build carries the command authority");
            let image = proof_image_id();
            // The first open on a fresh factory would take this name;
            // occupy it with an unlabelled foreign container first.
            let incumbent = format!("aiperf-agent-env-{}-{label}-w0-1", label.as_str().len());
            let created = std::process::Command::new("docker")
                .args(["create", "--name", &incumbent, &image])
                .output()
                .unwrap();
            assert!(created.status.success(), "create foreign: {created:?}");
            let incumbent_id = container_id(&incumbent);

            let workspace = tempfile::tempdir().unwrap();
            let result = factory
                .open(
                    &spec(image, workspace.path()),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label,
                        agent_deadline: None,
                    },
                )
                .await;
            let error = result.err();
            assert!(
                matches!(error, Some(EnvironmentError::Open(_))),
                "the conflicting create fails the open: {error:?}"
            );
            assert_eq!(
                container_id(&incumbent),
                incumbent_id,
                "the foreign incumbent was not deleted"
            );
            let removed = std::process::Command::new("docker")
                .args(["rm", "--force", &incumbent])
                .output()
                .unwrap();
            assert!(removed.status.success());
            reaper.drain().await;
        })
        .await;
}

/// Ownership correction: two factories sharing one worker id with
/// different run labels open distinct containers, and a stopped same-run
/// leftover occupying the next name is removed by the failed-open
/// compensation (verified-owned path) while the open still refuses.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires a Docker daemon and AIPERF_S5A_PROOF_IMAGE"]
async fn run_scoped_names_and_owned_leftover_removal() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
            let label_a = EnvLabel::new(nonce("run-a")).unwrap();
            let label_b = EnvLabel::new(nonce("run-b")).unwrap();
            let reaper = EnvironmentReaper::new(clock.clone(), 16, 30_000_000_000);
            let factory_a = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                .expect("factory a");
            let factory_b = DockerAgentEnvironmentFactory::cli(clock.clone(), lane_config("w0"))
                .expect("factory b");
            let image = proof_image_id();
            let workspace_a = tempfile::tempdir().unwrap();
            let workspace_b = tempfile::tempdir().unwrap();
            let guard_a = factory_a
                .open(
                    &spec(image.clone(), workspace_a.path()),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label_a,
                        agent_deadline: None,
                    },
                )
                .await
                .unwrap_or_else(|error| panic!("open a: {error}"));
            let guard_b = factory_b
                .open(
                    &spec(image.clone(), workspace_b.path()),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label_b,
                        agent_deadline: None,
                    },
                )
                .await
                .unwrap_or_else(|error| panic!("open b: {error}"));
            let container_a = format!("aiperf-agent-env-{}-{label_a}-w0-1", label_a.as_str().len());
            let container_b = format!("aiperf-agent-env-{}-{label_b}-w0-1", label_b.as_str().len());
            assert!(!container_absent(&container_a));
            assert!(!container_absent(&container_b));

            // A stopped leftover of the same run occupying the next open's
            // name: the compensation may remove it (verified same-run
            // label), and the open still refuses rather than colliding.
            let leftover = format!("aiperf-agent-env-{}-{label_a}-w0-2", label_a.as_str().len());
            let created = std::process::Command::new("docker")
                .args([
                    "create",
                    "--name",
                    &leftover,
                    "--label",
                    &format!("aiperf.agent.environment.run={label_a}"),
                    &image,
                ])
                .output()
                .unwrap();
            assert!(created.status.success(), "create leftover: {created:?}");
            let workspace = tempfile::tempdir().unwrap();
            let result = factory_a
                .open(
                    &spec(image, workspace.path()),
                    EnvironmentOpenContext {
                        reaper: &reaper,
                        clock: &clock,
                        label: &label_a,
                        agent_deadline: None,
                    },
                )
                .await;
            let error = result.err();
            assert!(
                matches!(error, Some(EnvironmentError::Open(_))),
                "the conflicting create refuses the open: {error:?}"
            );
            assert!(
                container_absent(&leftover),
                "the verified same-run leftover was removed by the compensation"
            );
            assert!(
                !container_absent(&container_a),
                "run a's live container is untouched"
            );
            assert!(
                !container_absent(&container_b),
                "run b's container is untouched"
            );

            guard_a.close().await.expect("close a");
            guard_b.close().await.expect("close b");
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
        })
        .await;
}
