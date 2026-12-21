// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Trusted-helper Docker transport witnesses: resource-free defaults and explicit live opt-in.

#[cfg(target_os = "linux")]
use crate::docker_integration::mechanism_fixture::admit;
use crate::docker_integration::mechanism_fixture::spec;
#[cfg(target_os = "linux")]
use crate::execution::contracts::execution::AUTHORITY_SOURCE_DIRECTORY;
use crate::execution::task_runtime::TaskAdmissionRequest;
#[cfg(target_os = "linux")]
use crate::execution::task_runtime::{LocalReader, LocalWriter};
#[cfg(target_os = "linux")]
use crate::execution::task_runtime::{TaskMechanism, TaskMechanismSource};
use crate::model::wire::task::protocol::CommandPurpose;
#[cfg(target_os = "linux")]
use crate::model::wire::task::protocol::Frame;
#[cfg(target_os = "linux")]
use crate::model::wire::task::protocol::{self as task_protocol, FrameKind};
#[cfg(target_os = "linux")]
use crate::model::wire::task::runtime::HelperMode;
use crate::model::wire::task::runtime::{TaskRole, TaskRuntimeError};
use aiperf_core::clock::Clock;
use aiperf_eval::docker::task_fixture::FixtureInteractiveMechanism;
#[cfg(target_os = "linux")]
use aiperf_eval::docker::task_fixture::{
    admitted_fixture_groups, harness, host_fixture_groups, write_record,
};
#[cfg(target_os = "linux")]
use aiperf_eval::docker::task_mechanism::DockerTaskMechanismSource;
use aiperf_eval::docker::{command_authority_available, task_mechanism::DockerTaskMechanism};
use std::rc::Rc;
use std::time::Duration;
#[cfg(target_os = "linux")]
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[cfg(target_os = "linux")]
#[test]
fn fixture_preflight_preserves_groups_or_reports_unavailable() {
    for groups in [Vec::new(), (0..256).collect::<Vec<libc::gid_t>>()] {
        assert_eq!(admitted_fixture_groups(groups.clone()), Some(groups));
    }
    assert!(admitted_fixture_groups((0..257).collect()).is_none());
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn trusted_helper_half_close_retains_transport_for_stop() {
    let Some(groups) = host_fixture_groups() else {
        return;
    };
    let Some(harness) = harness(aiperf_core::clock::RealClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
    spec.workspace = Some((workspace.path().to_path_buf(), "/work".to_owned()));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &format!("sha256:{}", "a".repeat(64)),
        &canonical,
        "t1",
    );
    tokio::task::LocalSet::new().run_until(async {
    let created = harness.mechanism.create(&prepared).await.expect("created");
    let helper = canonical.join(AUTHORITY_SOURCE_DIRECTORY).join("command-authority");
    assert!(helper.is_file());
    std::fs::write(harness.fixture.join("real-command-authority"), helper.as_os_str().as_encoded_bytes()).unwrap();
    for hold_after_eof in [false, true] {
        let dialogue = async {
            let mut transport = harness.mechanism.open_helper_stream(&created.identity, HelperMode::CommandV2).await.unwrap();
            let groups = groups.clone();
            let script = if hold_after_eof {
                "printf separate-stderr >&2; cat; printf '\\neof-observed\\n'; exec sleep 30"
            } else { "printf separate-stderr >&2; exec cat" };
            let request = task_protocol::CommandRequest {
                task: created.identity.task_id.clone(), command: format!("interactive-{hold_after_eof}"),
                purpose: task_protocol::CommandPurpose::Agent,
                argv: vec!["/bin/sh".into(), "-c".into(), script.into()],
                cwd: canonical.to_str().unwrap().into(),
                environment: std::collections::BTreeMap::from([("PATH".into(), "/usr/bin:/bin".into())]),
                // SAFETY: these getters have no arguments or side effects.
                uid: unsafe { libc::geteuid() }, gid: unsafe { libc::getegid() }, groups,
            };
            send_frame(&mut transport.input, FrameKind::Start, &request.encode().unwrap()).await.unwrap();
            let started = read_frame(&mut transport.output).await.unwrap().unwrap();
            assert_eq!(started.kind, FrameKind::Started);
            let identity = task_protocol::StartedIdentity::decode(&started.payload).unwrap();
            assert_eq!(identity.task, request.task);
            assert_eq!(identity.command, request.command);
            let payload = b"binary\0\xffpayload";
            for chunk in payload.chunks(3) {
                send_frame(&mut transport.input, FrameKind::Stdin, chunk).await.unwrap();
            }
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            while stdout.len() < payload.len() {
                let frame = read_frame(&mut transport.output).await.unwrap().unwrap();
                match frame.kind {
                    FrameKind::Stdout => stdout.extend(frame.payload),
                    FrameKind::Stderr => stderr.extend(frame.payload),
                    kind => panic!("child ended before interactive stdin echo: {kind:?}"),
                }
            }
            assert_eq!(stdout, payload);
            send_frame(&mut transport.input, FrameKind::StdinEof, &[]).await.unwrap();
            if hold_after_eof {
                while !stdout.ends_with(b"\neof-observed\n") {
                    let frame = read_frame(&mut transport.output).await.unwrap().unwrap();
                    match frame.kind {
                        FrameKind::Stdout => stdout.extend(frame.payload),
                        FrameKind::Stderr => stderr.extend(frame.payload),
                        kind => panic!("ignored EOF lost the live command: {kind:?}"),
                    }
                }
                send_frame(&mut transport.input, FrameKind::Stop, &[]).await.unwrap();
            }
            loop {
                let frame = read_frame(&mut transport.output).await.unwrap().unwrap();
                match frame.kind {
                    FrameKind::Stdout => stdout.extend(frame.payload),
                    FrameKind::Stderr => stderr.extend(frame.payload),
                    kind if kind == if hold_after_eof { FrameKind::Settled } else { FrameKind::Exited } => {
                        let exit_code = u32::from_be_bytes(frame.payload.try_into().unwrap());
                        if !hold_after_eof {
                            assert_eq!(exit_code, 0);
                        }
                        break;
                    }
                    kind => panic!("missing explicit child terminal frame: {kind:?}"),
                }
            }
            assert_eq!(stderr, b"separate-stderr");
            assert!(transport.completion.await.unwrap().is_success);
            drop(transport.input);
            drop(transport.custody);
        };
        tokio::time::timeout(Duration::from_secs(10), dialogue).await.expect("bounded physical helper dialogue");
    }
    assert!(harness.mechanism.delete(&created.identity).await.unwrap().is_absent);
    eprintln!("docker-helper-transport-witness-executed=normal-eof-and-stop");
}).await;
}

#[cfg(target_os = "linux")]
async fn read_frame(input: &mut LocalReader) -> Result<Option<Frame>, TaskRuntimeError> {
    let mut header = [0u8; task_protocol::HEADER_BYTES];
    match input.read(&mut header[..1]).await {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(_) => return Err(TaskRuntimeError::Transport),
    }
    input
        .read_exact(&mut header[1..])
        .await
        .map_err(|_| TaskRuntimeError::Protocol)?;
    let (kind, length) =
        task_protocol::decode_header(header).map_err(|_| TaskRuntimeError::Protocol)?;
    let mut payload = vec![0; length];
    input
        .read_exact(&mut payload)
        .await
        .map_err(|_| TaskRuntimeError::Protocol)?;
    Ok(Some(Frame { kind, payload }))
}

#[cfg(target_os = "linux")]
async fn send_frame(
    output: &mut LocalWriter,
    kind: FrameKind,
    payload: &[u8],
) -> Result<(), TaskRuntimeError> {
    let mut bytes = Vec::with_capacity(task_protocol::HEADER_BYTES + payload.len());
    task_protocol::write_frame(&mut bytes, kind, payload)
        .map_err(|_| TaskRuntimeError::Protocol)?;
    output
        .write_all(&bytes)
        .await
        .map_err(|_| TaskRuntimeError::Transport)?;
    output
        .flush()
        .await
        .map_err(|_| TaskRuntimeError::Transport)
}

async fn required_stdout(
    session: &mut crate::execution::task_runtime::TaskCommandSession,
    remaining: Duration,
) -> Result<Vec<u8>, TaskRuntimeError> {
    let bytes = session.read_stdout(remaining).await?;
    if bytes.is_empty() {
        return Err(TaskRuntimeError::Protocol);
    }
    Ok(bytes)
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn shared_runtime_agent_protocol_uses_the_real_docker_helper_transport() {
    if host_fixture_groups().is_none() {
        return;
    }
    for (helper_exit_fails, closes_early) in [(false, false), (true, false), (false, true)] {
        use crate::execution::{
            Deadline,
            task_runtime::{EvalTaskFactory, OpenTaskBudget},
        };
        use aiperf_workloads::agent::api::environment::{
            EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
        };
        let Some(harness) = harness(aiperf_core::clock::RealClock::new()) else {
            return;
        };
        assert!(!harness.mechanism.supports_agent_protocol());
        assert!(
            !DockerTaskMechanismSource::new()
                .ordinary_runtime_facts()
                .unwrap()
                .supports_agent_protocol
        );
        let workspace = tempfile::tempdir().unwrap();
        let canonical = std::fs::canonicalize(workspace.path()).unwrap();
        let helper = canonical
            .join(AUTHORITY_SOURCE_DIRECTORY)
            .join("command-authority");
        std::fs::write(
            harness.fixture.join("real-command-authority"),
            helper.as_os_str().as_encoded_bytes(),
        )
        .unwrap();
        let image = format!("sha256:{}", "a".repeat(64));
        write_record(
            &harness.fixture,
            "aiperf-task-runlab1-t1",
            &"b".repeat(64),
            &image,
            &canonical,
            "t1",
        );
        let mut task_spec = spec(&image);
        task_spec.workspace = Some((workspace.path().to_path_buf(), "/work".into()));
        task_spec.workdir = canonical.to_str().unwrap().into();
        task_spec
            .environment
            .insert("PATH".into(), "/usr/bin:/bin".into());
        let clock = harness.mechanism.clock_for_probe();
        let fixture = harness.fixture.clone();
        let mechanism = Rc::new(FixtureInteractiveMechanism {
            inner: Rc::new(harness.mechanism),
            has_interactive_support: true,
        });
        tokio::task::LocalSet::new()
            .run_until(async {
                let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
                let proof_reaper = reaper.clone();
                let mut proof = tokio::task::spawn_local(async move {
                    let label = EnvLabel::new("runlab1").unwrap();
                    let factory = EvalTaskFactory::new(mechanism);
                    let prepared = factory
                        .admit(TaskAdmissionRequest {
                            source_install: None,
                            topology: None,
                            spec: &task_spec,
                            label: &label,
                            task_id: "t1",
                            role: TaskRole::Agent,
                            execution: None,
                        })
                        .unwrap();
                    let provision = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                    let opened = factory
                        .open_task(
                            &prepared,
                            EnvironmentOpenContext {
                                reaper: &proof_reaper,
                                clock: &clock,
                                label: &label,
                                agent_deadline: None,
                            },
                            OpenTaskBudget::CurrentV1(provision),
                        )
                        .await
                        .unwrap();
                    assert_eq!(
                        std::fs::read(&helper).unwrap(),
                        crate::execution::command_authority::BYTES
                    );
                    opened.task.activate_agent(None).unwrap();
                    if helper_exit_fails {
                        std::fs::write(
                            fixture.join("helper-transport-fails"),
                            b"explicit transport exit 79",
                        )
                        .unwrap();
                    }
                    let script = if closes_early {
                        "printf separate-stderr >&2; exec cat"
                    } else {
                        "printf separate-stderr >&2; cat; printf '\\neof-observed\\n'; exec sleep 30"
                    };
                    let mut command = opened
                        .task
                        .command(
                            CommandPurpose::Agent,
                            vec!["/bin/sh".into(), "-c".into(), script.into()],
                        )
                        .unwrap();
                    command.lifetime = Some(Duration::from_secs(30));
                    let admission = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                    let mut session = opened
                        .task
                        .start_agent_protocol(command, &admission)
                        .await
                        .unwrap();
                    let payload = b"runtime\0\xffinteractive";
                    for chunk in payload.chunks(3) {
                        session
                            .write_stdin(chunk, Duration::from_secs(1))
                            .await
                            .unwrap();
                    }
                    let mut stdout = Vec::new();
                    while stdout.len() < payload.len() {
                        stdout.extend(required_stdout(&mut session, Duration::from_secs(1)).await.unwrap());
                    }
                    assert_eq!(stdout, payload);
                    let command_id = session.command_id().to_owned();
                    drop(session);
                    assert!(
                        opened.task.has_live_command(),
                        "observer drop retains actual command custody"
                    );
                    let mut session = opened.task.active_session().unwrap();
                    assert_eq!(session.command_id(), command_id);
                    session.close_stdin(Duration::from_secs(1)).await.unwrap();
                    assert!(matches!(
                        session.close_stdin(Duration::from_secs(1)).await,
                        Err(TaskRuntimeError::Admission)
                    ));
                    assert!(matches!(
                        session.write_stdin(b"late", Duration::from_secs(1)).await,
                        Err(TaskRuntimeError::Admission)
                    ));
                    if closes_early {
                        assert_eq!(required_stdout(&mut session, Duration::from_secs(1)).await, Err(TaskRuntimeError::Protocol));
                        let terminal = session.wait_terminal(Duration::from_secs(1)).await.unwrap();
                        assert_eq!(terminal.state(), crate::model::wire::task::runtime::CommandState::Exited { exit_code: 0 });
                        opened.guard.close().await.unwrap();
                        assert!(!fixture.join("alive").exists());
                        eprintln!("docker-helper-runtime-witness-executed=required-output-eof-detected");
                        return;
                    }
                    while !stdout.ends_with(b"\neof-observed\n") {
                        stdout.extend(required_stdout(&mut session, Duration::from_secs(1)).await.unwrap());
                    }
                    assert!(matches!(
                        session.wait_terminal(Duration::ZERO).await,
                        Err(TaskRuntimeError::Deadline)
                    ));
                    assert!(opened.task.has_live_command());
                    let settlement = session.settle(Duration::from_secs(5)).await;
                    if helper_exit_fails {
                        assert!(matches!(settlement, Err(TaskRuntimeError::Transport)));
                        assert!(
                            opened.task.has_live_command(),
                            "failed transport cannot release terminal authority"
                        );
                        opened.guard.close().await.unwrap();
                        assert!(!fixture.join("alive").exists());
                        assert!(matches!(
                            session.wait_terminal(Duration::ZERO).await,
                            Err(TaskRuntimeError::Closed)
                        ));
                        eprintln!("docker-helper-runtime-witness-executed=failed-transport-rejected");
                        return;
                    }
                    let evidence = opened
                        .task
                        .validate_agent_protocol_settlement(settlement.unwrap())
                        .await
                        .unwrap();
                    assert_eq!(evidence.command_id(), command_id);
                    assert_eq!(evidence.identity(), &opened.task.identity());
                    assert!(matches!(
                        evidence.state(),
                        crate::model::wire::task::runtime::CommandState::Settled { .. }
                    ));
                    assert_eq!(
                        session.observe(Duration::ZERO).await.unwrap().stderr,
                        b"separate-stderr"
                    );
                    opened
                        .task
                        .quiesce_agent(&Deadline::from_timeout(
                            clock.clone(),
                            Duration::from_secs(5),
                        ))
                        .await
                        .unwrap();
                    opened.guard.close().await.unwrap();
                    eprintln!("docker-helper-runtime-witness-executed=normal-stop-and-custody");
                });
                let joined = tokio::time::timeout(Duration::from_secs(240), &mut proof).await;
                let timed_out = joined.is_err();
                let result = match joined {
                    Ok(result) => result,
                    Err(_) => { proof.abort(); proof.await },
                };
                reaper.drain().await;
                assert_eq!(reaper.leaked_environments(), 0);
                assert!(!timed_out, "whole helper proof expired after guard unwinding and reaper drain");
                result.unwrap();
            })
            .await;
    }
}

/// Production admission stays refused before any command effect: the real
/// mechanism's predicate is false, so the factory query and
/// `start_agent_protocol` refuse without recording one new fixture CLI call.
/// Setup itself legitimately execs the real helper — admit_window_inputs
/// resolves the user-less spec's BackendDefault identity through a
/// CurrentIdentityV2 helper stream — so the real-command-authority marker is
/// staged before opening and the call snapshot is taken only afterward.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn docker_agent_protocol_refuses_before_helper_effects() {
    let Some(harness) = harness(aiperf_core::clock::RealClock::new()) else {
        return;
    };
    let fixture = harness.fixture.clone();
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::execution::{
                Deadline,
                task_runtime::{EvalTaskFactory, OpenTaskBudget},
            };
            use aiperf_workloads::agent::api::environment::{
                EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
            };
            let clock = harness.mechanism.clock_for_probe();
            let mechanism = Rc::new(harness.mechanism);
            assert!(!mechanism.supports_agent_protocol());
            let factory = EvalTaskFactory::new(mechanism.clone());
            assert!(!factory.supports_agent_protocol());
            let workspace = tempfile::tempdir().unwrap();
            let canonical = std::fs::canonicalize(workspace.path()).unwrap();
            let image = format!("sha256:{}", "a".repeat(64));
            write_record(
                &fixture,
                "aiperf-task-runlab1-t1",
                &"b".repeat(64),
                &image,
                &canonical,
                "t1",
            );
            let mut task_spec = spec(&image);
            task_spec.workspace = Some((workspace.path().to_path_buf(), "/work".into()));
            let helper = canonical
                .join(AUTHORITY_SOURCE_DIRECTORY)
                .join("command-authority");
            std::fs::write(
                fixture.join("real-command-authority"),
                helper.as_os_str().as_encoded_bytes(),
            )
            .unwrap();
            let label = EnvLabel::new("runlab1").unwrap();
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let proof_reaper = reaper.clone();
            let mut proof = tokio::task::spawn_local(async move {
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &task_spec,
                        label: &label,
                        task_id: "t1",
                        role: TaskRole::Agent,
                        execution: None,
                    })
                    .unwrap();
                let provision = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                // A CurrentV1 provision expiry surfaces to the caller as a bare
                // Uncertain (the `after_expiry` mapping) without naming the
                // stalled stage; the fixture records every CLI call, so on
                // failure dump how far provisioning progressed first.
                let opened = match factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &proof_reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::CurrentV1(provision),
                    )
                    .await
                {
                    Ok(opened) => opened,
                    Err(error) => {
                        let calls = fixture_call_count(&fixture);
                        eprintln!(
                            "open_task failed with {error:?} after {calls} recorded fixture calls"
                        );
                        for index in 0..calls {
                            eprintln!(
                                "fixture call {index}: {}",
                                std::fs::read_to_string(
                                    fixture.join("calls").join(index.to_string())
                                )
                                .unwrap_or_default()
                                .replace('\n', " ")
                            );
                        }
                        panic!("open_task failed: {error:?}");
                    }
                };
                assert!(helper.is_file(), "create staged the real helper");
                opened.task.activate_agent(None).unwrap();
                // Were the refusal lost, the real helper would exec and start a
                // command: the assertion and the zero call delta both catch it.
                let calls_before = fixture_call_count(&fixture);
                let mut command = opened
                    .task
                    .command(
                        CommandPurpose::Agent,
                        vec!["/bin/sh".into(), "-c".into(), "true".into()],
                    )
                    .unwrap();
                command.lifetime = Some(Duration::from_secs(30));
                let admission = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                assert!(matches!(
                    opened.task.start_agent_protocol(command, &admission).await,
                    Err(TaskRuntimeError::Unsupported)
                ));
                assert!(!opened.task.has_live_command());
                assert_eq!(
                    fixture_call_count(&fixture),
                    calls_before,
                    "a refused Agent-protocol start recorded no provider effect"
                );
                opened.guard.close().await.unwrap();
                eprintln!("docker-agent-protocol-refusal-witness-executed=no-helper-effects");
            });
            let joined = tokio::time::timeout(Duration::from_secs(240), &mut proof).await;
            let timed_out = joined.is_err();
            let result = match joined {
                Ok(result) => result,
                Err(_) => {
                    proof.abort();
                    proof.await
                }
            };
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
            assert!(
                !timed_out,
                "helper proof expired after guard unwinding and reaper drain"
            );
            result.unwrap();
        })
        .await;
}

/// Fixture CLI invocations recorded so far (the fixture's flock-serialized
/// counter; zero when no call was ever recorded).
#[cfg(target_os = "linux")]
fn fixture_call_count(fixture: &std::path::Path) -> usize {
    std::fs::read_to_string(fixture.join("counter"))
        .ok()
        .and_then(|text| text.trim().parse().ok())
        .unwrap_or(0)
}

/// Opt-in live Docker session proof; fixture integration alone never enables production admission.
#[tokio::test(flavor = "current_thread")]
#[ignore = "native daemon proof; requires approved Docker access and AIPERF_EVAL_DOCKER_NATIVE_IMAGE"]
async fn native_agent_protocol_half_close_and_stop() {
    use crate::execution::{
        Deadline,
        task_runtime::{EvalTaskFactory, OpenTaskBudget},
    };
    use aiperf_workloads::agent::api::environment::{
        EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
    };
    assert!(
        command_authority_available(),
        "native proof requires the actual static helper"
    );
    let image = std::env::var("AIPERF_EVAL_DOCKER_NATIVE_IMAGE")
        .expect("native proof requires an owned immutable fixture image");
    let digest = image
        .strip_prefix("sha256:")
        .expect("qualification requires the immutable Docker image ID");
    assert!(digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    let label = EnvLabel::new(format!(
        "native-agent-protocol-{}",
        uuid::Uuid::new_v4().simple()
    ))
    .unwrap();
    eprintln!(
        "native-agent-protocol-label={} image={image}",
        label.as_str()
    );
    tokio::task::LocalSet::new().run_until(async {
        let reaper = EnvironmentReaper::new(clock.clone(), 4, 30_000_000_000);
        let proof_reaper = reaper.clone();
        let mut proof = tokio::task::spawn_local(async move {
            let mechanism = Rc::new(FixtureInteractiveMechanism {
                inner: Rc::new(DockerTaskMechanism::new(clock.clone()).unwrap()),
                has_interactive_support: true,
            });
            let factory = EvalTaskFactory::new(mechanism);
            let prepared = factory.admit(TaskAdmissionRequest {
                source_install: None, topology: None, spec: &spec(&image), label: &label,
                task_id: "native-agent-protocol", role: TaskRole::Agent, execution: None,
            }).unwrap();
            let opened = factory.open_task(&prepared, EnvironmentOpenContext {
                reaper: &proof_reaper, clock: &clock, label: &label, agent_deadline: None,
            }, OpenTaskBudget::CurrentV1(Deadline::from_timeout(clock.clone(), Duration::from_secs(120)))).await.unwrap();
            let generation = opened.task.identity().generation.clone();
            eprintln!("native-agent-protocol-opened-generation={generation}");
            opened.task.activate_agent(None).unwrap();
            for hold_after_eof in [false, true] {
                let script = if hold_after_eof {
                    "printf separate-stderr >&2; cat; printf '\\neof-observed\\n'; exec sleep 30"
                } else { "printf separate-stderr >&2; exec cat" };
                let mut command = opened.task.command(CommandPurpose::Agent,
                    vec!["/bin/sh".into(), "-c".into(), script.into()]).unwrap();
                command.lifetime = Some(Duration::from_secs(30));
                let admission = Deadline::from_timeout(clock.clone(), Duration::from_secs(10));
                let mut session = opened.task.start_agent_protocol(command, &admission).await.unwrap();
                let payload = b"native\0\xffinteractive";
                for chunk in payload.chunks(3) {
                    session.write_stdin(chunk, Duration::from_secs(5)).await.unwrap();
                }
                let mut stdout = Vec::new();
                while stdout.len() < payload.len() {
                    stdout.extend(required_stdout(&mut session, Duration::from_secs(5)).await.unwrap());
                }
                assert_eq!(stdout, payload);
                let command_id = session.command_id().to_owned();
                drop(session);
                assert!(opened.task.has_live_command());
                let mut session = opened.task.active_session().unwrap();
                assert_eq!(session.command_id(), command_id);
                session.close_stdin(Duration::from_secs(5)).await.unwrap();
                assert!(matches!(session.write_stdin(b"late", Duration::from_secs(1)).await, Err(TaskRuntimeError::Admission)));
                let settlement = if hold_after_eof {
                    while !stdout.ends_with(b"\neof-observed\n") {
                        stdout.extend(required_stdout(&mut session, Duration::from_secs(5)).await.unwrap());
                    }
                    assert!(matches!(session.wait_terminal(Duration::ZERO).await, Err(TaskRuntimeError::Deadline)));
                    assert!(opened.task.has_live_command());
                    session.settle(Duration::from_secs(10)).await.unwrap()
                } else {
                    session.wait_terminal(Duration::from_secs(10)).await.unwrap()
                };
                let settlement = opened.task.validate_agent_protocol_settlement(settlement).await.unwrap();
                assert_eq!(settlement.command_id(), command_id);
                assert_eq!(settlement.identity(), &opened.task.identity());
                if hold_after_eof {
                    assert!(matches!(settlement.state(), crate::model::wire::task::runtime::CommandState::Settled { .. }));
                } else {
                    assert_eq!(settlement.state(), crate::model::wire::task::runtime::CommandState::Exited { exit_code: 0 });
                }
                assert_eq!(session.observe(Duration::ZERO).await.unwrap().stderr, b"separate-stderr");
            }
            opened.task.quiesce_agent(&Deadline::from_timeout(clock.clone(), Duration::from_secs(10))).await.unwrap();
            opened.guard.close().await.unwrap();
            eprintln!("native-agent-protocol-closed-generation={generation}");
        });
        let joined = tokio::time::timeout(Duration::from_secs(240), &mut proof).await;
                let timed_out = joined.is_err();
                let result = match joined {
                    Ok(result) => result,
                    Err(_) => { proof.abort(); proof.await },
                };
        reaper.drain().await;
        assert_eq!(reaper.leaked_environments(), 0);
        assert!(!timed_out, "whole helper proof expired after guard unwinding and reaper drain");
                result.unwrap();
    }).await;
}

/// Two acknowledged request/response exchanges on one session before the
/// explicit half-close: the one-chunk input queue sustains ordered writes and
/// the child observes both payloads before EOF; natural exit needs no Stop.
#[cfg(target_os = "linux")]
#[tokio::test(flavor = "current_thread")]
async fn shared_runtime_agent_protocol_second_exchange_precedes_eof() {
    let Some(_groups) = host_fixture_groups() else {
        return;
    };
    let Some(harness) = harness(aiperf_core::clock::RealClock::new()) else {
        return;
    };
    let fixture = harness.fixture.clone();
    let workspace = tempfile::tempdir().unwrap();
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    let helper = canonical
        .join(AUTHORITY_SOURCE_DIRECTORY)
        .join("command-authority");
    std::fs::write(
        fixture.join("real-command-authority"),
        helper.as_os_str().as_encoded_bytes(),
    )
    .unwrap();
    let image = format!("sha256:{}", "a".repeat(64));
    write_record(
        &fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &image,
        &canonical,
        "t1",
    );
    let mut task_spec = spec(&image);
    task_spec.workspace = Some((workspace.path().to_path_buf(), "/work".into()));
    task_spec.workdir = canonical.to_str().unwrap().into();
    task_spec
        .environment
        .insert("PATH".into(), "/usr/bin:/bin".into());
    let clock = harness.mechanism.clock_for_probe();
    let mechanism = Rc::new(FixtureInteractiveMechanism {
        inner: Rc::new(harness.mechanism),
        has_interactive_support: true,
    });
    tokio::task::LocalSet::new()
        .run_until(async {
            use crate::execution::{
                Deadline,
                task_runtime::{EvalTaskFactory, OpenTaskBudget},
            };
            use aiperf_workloads::agent::api::environment::{
                EnvLabel, EnvironmentOpenContext, EnvironmentReaper,
            };
            let reaper = EnvironmentReaper::new(clock.clone(), 4, 5_000_000_000);
            let proof_reaper = reaper.clone();
            let mut proof = tokio::task::spawn_local(async move {
                let label = EnvLabel::new("runlab1").unwrap();
                let factory = EvalTaskFactory::new(mechanism);
                let prepared = factory
                    .admit(TaskAdmissionRequest {
                        source_install: None,
                        topology: None,
                        spec: &task_spec,
                        label: &label,
                        task_id: "t1",
                        role: TaskRole::Agent,
                        execution: None,
                    })
                    .unwrap();
                let provision = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                // A CurrentV1 provision expiry surfaces to the caller as a bare
                // Uncertain (the `after_expiry` mapping) without naming the
                // stalled stage; the fixture records every CLI call, so on
                // failure dump how far provisioning progressed first.
                let opened = match factory
                    .open_task(
                        &prepared,
                        EnvironmentOpenContext {
                            reaper: &proof_reaper,
                            clock: &clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        OpenTaskBudget::CurrentV1(provision),
                    )
                    .await
                {
                    Ok(opened) => opened,
                    Err(error) => {
                        let calls = fixture_call_count(&fixture);
                        eprintln!(
                            "open_task failed with {error:?} after {calls} recorded fixture calls"
                        );
                        for index in 0..calls {
                            eprintln!(
                                "fixture call {index}: {}",
                                std::fs::read_to_string(
                                    fixture.join("calls").join(index.to_string())
                                )
                                .unwrap_or_default()
                                .replace('\n', " ")
                            );
                        }
                        panic!("open_task failed: {error:?}");
                    }
                };
                assert!(helper.is_file());
                opened.task.activate_agent(None).unwrap();
                let mut command = opened
                    .task
                    .command(
                        CommandPurpose::Agent,
                        vec![
                            "/bin/sh".into(),
                            "-c".into(),
                            "printf separate-stderr >&2; exec cat".into(),
                        ],
                    )
                    .unwrap();
                command.lifetime = Some(Duration::from_secs(30));
                let admission = Deadline::from_timeout(clock.clone(), Duration::from_secs(5));
                let mut session = opened
                    .task
                    .start_agent_protocol(command, &admission)
                    .await
                    .unwrap();
                let mut expected = Vec::new();
                let mut stdout = Vec::new();
                for payload in [
                    b"first\0exchange".as_slice(),
                    b"second\xffexchange".as_slice(),
                ] {
                    for chunk in payload.chunks(3) {
                        session
                            .write_stdin(chunk, Duration::from_secs(1))
                            .await
                            .unwrap();
                    }
                    expected.extend_from_slice(payload);
                    while stdout.len() < expected.len() {
                        stdout.extend(
                            required_stdout(&mut session, Duration::from_secs(1))
                                .await
                                .unwrap(),
                        );
                    }
                    assert_eq!(stdout, expected, "each exchange echoes in order before EOF");
                }
                session.close_stdin(Duration::from_secs(1)).await.unwrap();
                let terminal = session.wait_terminal(Duration::from_secs(5)).await.unwrap();
                assert_eq!(
                    terminal.state(),
                    crate::model::wire::task::runtime::CommandState::Exited { exit_code: 0 }
                );
                let evidence = opened
                    .task
                    .validate_agent_protocol_settlement(terminal)
                    .await
                    .unwrap();
                assert_eq!(evidence.command_id(), session.command_id());
                assert_eq!(evidence.identity(), &opened.task.identity());
                assert_eq!(
                    session.observe(Duration::ZERO).await.unwrap().stderr,
                    b"separate-stderr"
                );
                opened
                    .task
                    .quiesce_agent(&Deadline::from_timeout(
                        clock.clone(),
                        Duration::from_secs(5),
                    ))
                    .await
                    .unwrap();
                opened.guard.close().await.unwrap();
                eprintln!("docker-helper-runtime-witness-executed=second-exchange-before-eof");
            });
            let joined = tokio::time::timeout(Duration::from_secs(240), &mut proof).await;
            let timed_out = joined.is_err();
            let result = match joined {
                Ok(result) => result,
                Err(_) => {
                    proof.abort();
                    proof.await
                }
            };
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0);
            assert!(
                !timed_out,
                "helper proof expired after guard unwinding and reaper drain"
            );
            result.unwrap();
        })
        .await;
}
