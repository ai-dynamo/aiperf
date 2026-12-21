// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Focused Docker task-mechanism tests: admission validation, exact create
//! argv parity, identity/generation proofs and the framed helper transport,
//! driven through a fixture CLI (real process spawn and pipes, no daemon).

use crate::docker_integration::mechanism_fixture::{admit, spec};
use crate::execution::contracts::execution::{AUTHORITY_SOURCE_DIRECTORY, RUN_LABEL};
use crate::execution::task_runtime::{
    HelperTransport, LocalBoxFuture, PreparedTaskOpen, TaskAdmissionRequest, TaskContextRequest,
    TaskHomePolicy, TaskMechanism, TaskPreparationRetirement, TaskUserResolution,
};
use crate::model::wire::task::runtime::{
    DeletionObservation, HelperMode, OwnedTaskIdentity, TargetObservation, TaskPathProtections,
    TaskRuntimeError,
};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::clock::timeout;
use aiperf_eval::docker::task_mechanism::probe::parse_container_config;
use aiperf_eval::docker::{
    PUBLIC_NETWORK_LEASE, command_authority_available, task_mechanism::DockerTaskMechanism,
};
use std::{collections::BTreeMap, path::Path, process::Stdio, rc::Rc};
const DEFAULT_ENV_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";
const TASK_LABEL: &str = "aiperf.eval.task";
#[cfg(unix)]
use crate::execution::contracts::execution::AUTHORITY_TARGET;
#[cfg(unix)]
use crate::model::wire::task::protocol::{self as task_protocol, FrameKind};
#[cfg(unix)]
use crate::model::wire::task::runtime::TaskRole;
#[cfg(unix)]
use aiperf_eval::docker::task_fixture::{
    harness, read_call, write_fixture_cli, write_record, write_record_config, write_record_template,
};
#[cfg(unix)]
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Degraded builds carry no static authority; authority-backed pins skip.
#[cfg(unix)]
fn authority_or_skip() -> bool {
    if command_authority_available() {
        return true;
    }
    eprintln!("degraded build carries no static authority; authority-backed pin not exercised");
    false
}

/// An omitted, null or empty image `Config.User` takes the backend's default
/// exec identity: the factory admits with no pinned context, and post-ready
/// preparation returns `BackendDefault` for the runtime's kernel-identity
/// observation — never an assumed root literal, and the image metadata stays
/// untouched. An explicit authored or configured user still pins an exact
/// lookup.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn default_image_user_resolves_through_the_backend_default_identity() {
    for (config, authored, expected) in [
        (r#"{"Env":["A=1"]}"#, None, None),
        (r#"{"User":null,"Env":[]}"#, None, None),
        (r#"{"User":"","Env":[]}"#, None, None),
        // An explicit authored user stays selected without changing image defaults.
        (r#"{"User":""}"#, Some("0:0"), None),
        // A configured image user applies when the spec authors none.
        (r#"{"User":"agent"}"#, None, Some("agent")),
    ] {
        if !authority_or_skip() {
            return;
        }
        let root = tempfile::tempdir().expect("fixture root");
        let fixture = root.path().join("fixture");
        std::fs::create_dir_all(&fixture).expect("fixture directory");
        let cli = write_fixture_cli(&fixture);
        let mechanism = Rc::new(
            DockerTaskMechanism::with_cli_for_test(
                &cli.to_string_lossy(),
                aiperf_core::clock::RealClock::new(),
            )
            .expect("authority present on this build"),
        );
        let factory = crate::execution::task_runtime::EvalTaskFactory::new(mechanism.clone());
        let mut spec = spec("sha256:proof");
        spec.user = authored.map(str::to_owned);
        let prepared = factory
            .admit(TaskAdmissionRequest {
                source_install: None,
                topology: None,
                spec: &spec,
                label: &aiperf_workloads::agent::api::environment::EnvLabel::new("runlab1")
                    .expect("valid label"),
                task_id: "default-user",
                role: TaskRole::Agent,
                execution: None,
            })
            .expect("an image without a configured user admits");
        assert_eq!(
            prepared.inputs.user.as_deref(),
            authored,
            "the shared factory retains the authored selection: {config}"
        );
        write_record_template(
            &fixture,
            "aiperf-task-runlab1-default-user",
            &"b".repeat(64),
            "sha256:proof",
            "default-user",
        );
        write_record_config(&fixture, config);
        let prepared = mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        let created = mechanism.create(&prepared).await.expect("created");
        let context = mechanism
            .command_context_base(&created.identity)
            .await
            .expect("context resolution");
        match expected {
            None => assert_eq!(
                context.user,
                TaskUserResolution::BackendDefault,
                "image config {config}"
            ),
            Some(explicit) => assert_eq!(
                context.user,
                TaskUserResolution::Lookup(explicit.to_owned()),
                "image config {config}"
            ),
        }
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn create_preserves_entrypoint_keepalive_and_proves_identity() {
    for (cpus, platform) in [
        (1.5, None),
        (0.0001, Some("")),
        (5_000_000.0, Some("linux/arm64/v8")),
    ] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        let workspace = tempfile::tempdir().expect("workspace");
        let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
        spec.workspace = Some((workspace.path().to_path_buf(), "/work".to_owned()));
        spec.cpus = Some(aiperf_core::host_probe::cpu::CpuLimit::try_from(cpus).unwrap());
        spec.image_platform = platform.map(str::to_owned);
        spec.memory_bytes = Some(268_435_456);
        spec.accelerators.gpus = Some(2);
        // Docker accepts but ignores type preferences, even unknown GKE aliases.
        spec.accelerators.gpu_types = Some(vec!["unknown-type".into()]);
        let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        let canonical = std::fs::canonicalize(workspace.path()).unwrap();
        // The record references the source create is about to stage; it is read
        // only by the post-start inspection, after staging exists.
        write_record(
            &harness.fixture,
            "aiperf-task-runlab1-t1",
            &"b".repeat(64),
            &format!("sha256:{}", "a".repeat(64)),
            &canonical,
            "t1",
        );
        let created = harness.mechanism.create(&prepared).await.expect("created");
        assert!(created.is_ready);
        assert_eq!(created.identity.generation, "b".repeat(64));
        assert_eq!(created.context, None);
        let source = canonical.join(AUTHORITY_SOURCE_DIRECTORY);
        let source_display = source.display().to_string();
        let mut expected = vec![
            "create".to_owned(),
            "--init".to_owned(),
            "--name".to_owned(),
            "aiperf-task-runlab1-t1".to_owned(),
            "--network".to_owned(),
            "none".to_owned(),
            "--label".to_owned(),
            format!("{RUN_LABEL}=runlab1"),
            "--label".to_owned(),
            format!("{TASK_LABEL}=t1"),
            "--pull".to_owned(),
            "never".to_owned(),
            "--no-healthcheck".to_owned(),
            "--workdir".to_owned(),
            "/work".to_owned(),
            "--cpus".to_owned(),
            cpus.to_string(),
            "--memory".to_owned(),
            "268435456".to_owned(),
            "--gpus".to_owned(),
            "2".to_owned(),
            "--mount".to_owned(),
            format!("type=bind,source={},target=/work", canonical.display()),
            "--mount".to_owned(),
            format!("type=bind,source={source_display},target=/aiperf-command-authority,readonly"),
            "--tmpfs".to_owned(),
            format!("/work/{AUTHORITY_SOURCE_DIRECTORY}:ro,nosuid,nodev,noexec,size=4096"),
            format!("sha256:{}", "a".repeat(64)),
            "sleep".to_owned(),
            "infinity".to_owned(),
        ];
        if let Some(platform) = platform {
            expected.splice(15..15, ["--platform".to_owned(), platform.to_owned()]);
        }
        // calls: 0 = create, 1 = start, 2 = observe inspect (admission is pure).
        assert_eq!(
            read_call(&harness.fixture, 0),
            expected,
            "exact create argv"
        );
        assert_eq!(
            read_call(&harness.fixture, 1),
            ["start", "aiperf-task-runlab1-t1"]
        );
        assert_eq!(
            read_call(&harness.fixture, 2),
            [
                "container",
                "inspect",
                "--format",
                "{{json .}}",
                "aiperf-task-runlab1-t1"
            ]
        );
        // The staged bytes are exactly the compiled static authority.
        assert_eq!(
            std::fs::read(source.join("command-authority")).expect("staged authority"),
            crate::execution::command_authority::BYTES
        );
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn unrestricted_network_is_managed_at_create_not_admission() {
    for existing in [false, true] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        if existing {
            std::fs::write(harness.fixture.join("network-state"), "bridge false\n").unwrap();
        }
        let mut spec = spec("sha256:proof");
        spec.network_lease = "unrestricted".into();
        let prepared = admit(&harness.mechanism, &spec, "public").unwrap();
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        assert_eq!(
            harness
                .mechanism
                .preparation_network_for_probe(&prepared.identity)
                .unwrap(),
            PUBLIC_NETWORK_LEASE
        );
        assert!(
            !harness.fixture.join("calls").join("0").exists(),
            "admission performed no daemon work"
        );
        assert!(!harness.fixture.join("network-created").exists());
        write_record_template(
            &harness.fixture,
            "aiperf-task-runlab1-public",
            &"b".repeat(64),
            "sha256:proof",
            "public",
        );
        assert!(harness.mechanism.create(&prepared).await.unwrap().is_ready);
        assert_eq!(
            read_call(&harness.fixture, 0),
            [
                "network",
                "inspect",
                "--format",
                "{{.Driver}} {{.Internal}}",
                PUBLIC_NETWORK_LEASE
            ]
        );
        let create_index = if existing { 1 } else { 2 };
        if !existing {
            assert_eq!(
                read_call(&harness.fixture, 1),
                ["network", "create", PUBLIC_NETWORK_LEASE]
            );
        }
        assert_eq!(harness.fixture.join("network-created").exists(), !existing);
        let create = read_call(&harness.fixture, create_index);
        assert_eq!(create[0], "create");
        assert!(
            create
                .windows(2)
                .any(|pair| pair == ["--network", PUBLIC_NETWORK_LEASE])
        );
        assert!(
            !create
                .iter()
                .any(|argument| argument == "unrestricted" || argument == "bridge")
        );
        harness.mechanism.delete(&prepared.identity).await.unwrap();
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_network_creation_race_requalifies_the_winning_network() {
    for winner in ["bridge false\n", "bridge true\n", "overlay false\n"] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        std::fs::write(harness.fixture.join("network-race-state"), winner).unwrap();
        let mut spec = spec("sha256:proof");
        spec.network_lease = "unrestricted".into();
        let prepared = admit(&harness.mechanism, &spec, "race").unwrap();
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        write_record_template(
            &harness.fixture,
            "aiperf-task-runlab1-race",
            &"b".repeat(64),
            "sha256:proof",
            "race",
        );
        let created = harness.mechanism.create(&prepared).await;
        assert_eq!(
            read_call(&harness.fixture, 1),
            ["network", "create", PUBLIC_NETWORK_LEASE]
        );
        assert_eq!(read_call(&harness.fixture, 2)[..2], ["network", "inspect"]);
        if winner == "bridge false\n" {
            assert!(created.unwrap().is_ready);
            assert_eq!(read_call(&harness.fixture, 3)[0], "create");
            harness.mechanism.delete(&prepared.identity).await.unwrap();
        } else {
            assert_eq!(created.unwrap_err(), TaskRuntimeError::Admission);
            assert!(read_call(&harness.fixture, 3).is_empty());
            assert!(!harness.fixture.join("alive").exists());
        }
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_network_refuses_foreign_existing_network_and_failed_creation() {
    for state in [Some("bridge true\n"), Some("overlay false\n"), None] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        if let Some(state) = state {
            std::fs::write(harness.fixture.join("network-state"), state).unwrap();
        } else {
            std::fs::write(harness.fixture.join("network-create-error"), "").unwrap();
        }
        let mut spec = spec("sha256:proof");
        spec.network_lease = "unrestricted".into();
        let prepared = admit(&harness.mechanism, &spec, "refused").unwrap();
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        assert!(harness.mechanism.create(&prepared).await.is_err());
        assert!(!harness.fixture.join("alive").exists());
        assert!(!harness.fixture.join("network-created").exists());
        for index in 0..4 {
            assert_ne!(
                read_call(&harness.fixture, index)
                    .first()
                    .map(String::as_str),
                Some("create")
            );
        }
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn docker_explicit_namespace_and_no_network_are_not_reinterpreted() {
    for network in ["none", "container:captured-sidecar"] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        let mut spec = spec("sha256:proof");
        spec.network_lease = network.into();
        let prepared = admit(&harness.mechanism, &spec, "explicit").unwrap();
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        write_record_template(
            &harness.fixture,
            "aiperf-task-runlab1-explicit",
            &"b".repeat(64),
            "sha256:proof",
            "explicit",
        );
        harness.mechanism.create(&prepared).await.unwrap();
        let create = read_call(&harness.fixture, 0);
        assert_eq!(create[0], "create");
        assert!(create.windows(2).any(|pair| pair == ["--network", network]));
        assert!(!harness.fixture.join("network-created").exists());
        harness.mechanism.delete(&prepared.identity).await.unwrap();
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_network_ensure_is_bounded_by_the_injected_clock() {
    struct ExpiringClock;
    impl Clock for ExpiringClock {
        fn now_ns(&self) -> i64 {
            0
        }
        fn sleep(
            self: Rc<Self>,
            ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            // Only the 30 s deadline expires. The one other sleep, the spawn
            // retry's 200 ms backoff after a transient refusal, never
            // completes, so `timeout_at`'s biased select still returns the
            // deadline. Any other duration is a changed bound.
            if ns == 30_000_000_000 {
                Box::pin(async { tokio::task::yield_now().await })
            } else {
                assert_eq!(ns, 200_000_000, "unexpected sleep duration");
                Box::pin(std::future::pending())
            }
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            aiperf_core::clock::drive_local(body)
        }
    }
    let Some(mut harness) = harness(RealClock::new()) else {
        return;
    };
    harness
        .mechanism
        .qualified_connection_for_probe()
        .await
        .unwrap();
    // Remain pending regardless of fixture/process scheduling; exec leaves no
    // shell child behind when the bounded transport drops its CLI process.
    std::fs::write(
        harness.mechanism.cli_for_probe(),
        "#!/bin/sh\nexec sleep 300\n",
    )
    .unwrap();
    harness
        .mechanism
        .replace_clock_for_probe(Rc::new(ExpiringClock));
    assert_eq!(
        harness.mechanism.ensure_public_network_for_probe().await,
        Err(TaskRuntimeError::Deadline)
    );
}

/// Every `network` invocation the fixture recorded, in spawn order.
#[cfg(unix)]
fn network_calls(fixture: &Path) -> Vec<Vec<String>> {
    let total = std::fs::read_to_string(fixture.join("counter"))
        .unwrap_or_default()
        .trim()
        .parse::<usize>()
        .unwrap_or(0);
    (0..total)
        .map(|index| read_call(fixture, index))
        .filter(|call| call.first().map(String::as_str) == Some("network"))
        .collect()
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_network_ensure_requalifies_the_bridge_on_every_create() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    std::fs::write(harness.fixture.join("network-state"), "bridge false\n").unwrap();
    let mut spec = spec("sha256:proof");
    spec.network_lease = "unrestricted".into();
    for task_id in ["m1", "m2"] {
        let prepared = admit(&harness.mechanism, &spec, task_id).expect("admitted");
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        write_record_template(
            &harness.fixture,
            &format!("aiperf-task-runlab1-{task_id}"),
            &"b".repeat(64),
            "sha256:proof",
            task_id,
        );
        harness.mechanism.create(&prepared).await.expect("created");
    }
    // No ensured memo: every create re-qualifies the bridge with a fresh
    // inspect, so a deleted-and-replaced network can never pass on stale
    // process state.
    let calls = network_calls(&harness.fixture);
    let inspect = || {
        vec![
            "network",
            "inspect",
            "--format",
            "{{.Driver}} {{.Internal}}",
            PUBLIC_NETWORK_LEASE,
        ]
        .into_iter()
        .map(str::to_owned)
        .collect::<Vec<_>>()
    };
    assert_eq!(calls, [inspect(), inspect()]);
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn public_network_ensure_reproves_on_every_create_after_a_failure() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    std::fs::write(harness.fixture.join("network-state"), "bridge false\n").unwrap();
    let mut spec = spec("sha256:proof");
    spec.network_lease = "unrestricted".into();
    let create = async |task_id: &str| {
        let prepared = admit(&harness.mechanism, &spec, task_id).expect("admitted");
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        write_record_template(
            &harness.fixture,
            &format!("aiperf-task-runlab1-{task_id}"),
            &"b".repeat(64),
            "sha256:proof",
            task_id,
        );
        prepared
    };
    let first = create("m1").await;
    harness
        .mechanism
        .create(&first)
        .await
        .expect("first create");
    std::fs::write(harness.fixture.join("create-error"), "").unwrap();
    let second = create("m2").await;
    assert!(harness.mechanism.create(&second).await.is_err());
    std::fs::remove_file(harness.fixture.join("create-error")).unwrap();
    // No memo reset is needed: the next create re-proves the network as a
    // matter of course.
    let third = create("m3").await;
    harness
        .mechanism
        .create(&third)
        .await
        .expect("third create");
    let inspects = network_calls(&harness.fixture)
        .iter()
        .filter(|call| call.get(1).map(String::as_str) == Some("inspect"))
        .count();
    assert_eq!(inspects, 3, "every create re-proves the network");
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn create_refuses_an_image_identity_substitution() {
    let Some(harness) = harness(RealClock::new()) else {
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
    // The observation resolves a DIFFERENT image than the admitted one.
    write_record(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &format!("sha256:{}", "c".repeat(64)),
        &canonical,
        "t1",
    );
    let result = harness.mechanism.create(&prepared).await;
    assert!(matches!(result, Err(TaskRuntimeError::Identity)));
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn helper_stream_carries_framed_bytes_and_explicit_completion() {
    let Some(harness) = harness(RealClock::new()) else {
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
    tokio::task::LocalSet::new()
        .run_until(async {
            let created = harness.mechanism.create(&prepared).await.expect("created");
            let mut transport = harness
                .mechanism
                .open_helper_stream(&created.identity, HelperMode::CommandV2)
                .await
                .expect("helper stream");
            // Framed bytes flow over the raw duplex untouched.
            let mut encoded = Vec::new();
            task_protocol::write_frame(&mut encoded, FrameKind::Stdout, b"payload\x00bytes")
                .expect("frame");
            transport.input.write_all(&encoded).await.expect("write");
            transport.input.flush().await.expect("flush");
            let mut echo = vec![0u8; encoded.len()];
            transport.output.read_exact(&mut echo).await.expect("echo");
            assert_eq!(echo, encoded);
            // calls: 0 create, 1 start, 2 observe inspect, 3 exec (admission
            // is pure, and the open rides no pre/post-attach inspect pair: the
            // exec addresses the exact pinned generation). The echo above
            // proves the exec recorder completed (the child reached
            // `exec cat`), so slot 3 is recorded.
            let id = "b".repeat(64);
            let expected_exec = [
                "exec",
                "-i",
                "--user",
                "0:0",
                id.as_str(),
                "/aiperf-command-authority/command-authority",
                "framed-v2",
            ];
            assert_eq!(
                read_call(&harness.fixture, 3),
                expected_exec,
                "the exec argv is exactly the pinned root helper identity, the \
                 helper path, and the fixed mode"
            );
            assert!(
                !harness.fixture.join("calls").join("4").exists(),
                "no inspect pair rides a cleanly opened helper stream"
            );
            // Explicit exec status, never EOF inference: the echo process ends
            // only when its input closes here.
            drop(transport.input);
            let status = transport.completion.await.expect("completion");
            assert!(status.is_success);
            drop(transport.custody);
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn helper_stream_refuses_an_unpinned_generation() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let spec = spec(&format!("sha256:{}", "a".repeat(64)));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    tokio::task::LocalSet::new()
        .run_until(async {
            let result = harness
                .mechanism
                .open_helper_stream(&prepared.identity, HelperMode::CommandV2)
                .await;
            assert!(matches!(result, Err(TaskRuntimeError::Identity)));
            assert!(
                !harness.fixture.join("calls").join("0").exists(),
                "no exec was spawned for an unpinned generation"
            );
        })
        .await;
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn delete_removes_only_the_exact_owned_generation() {
    let Some(harness) = harness(RealClock::new()) else {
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
    let created = harness.mechanism.create(&prepared).await.expect("created");
    let deleted = harness
        .mechanism
        .delete(&created.identity)
        .await
        .expect("deleted");
    assert!(deleted.is_absent);
    // calls: 0 create, 1 start, 2 observe inspect, 3 delete pre-inspect,
    // 4 rm, 5 absence re-inspect (admission is pure).
    assert_eq!(
        read_call(&harness.fixture, 4),
        ["rm", "--force", "--volumes", &"b".repeat(64)]
    );
    // Deletion is idempotent against an already-absent generation.
    let again = harness
        .mechanism
        .delete(&created.identity)
        .await
        .expect("absent again");
    assert!(again.is_absent);
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn delete_never_removes_a_foreign_replacement() {
    let Some(harness) = harness(RealClock::new()) else {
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
    let created = harness.mechanism.create(&prepared).await.expect("created");
    // A foreign container (same generation query, different name) now answers.
    write_record(
        &harness.fixture,
        "someone-else",
        &"b".repeat(64),
        &format!("sha256:{}", "a".repeat(64)),
        &canonical,
        "t1",
    );
    let result = harness.mechanism.delete(&created.identity).await;
    assert!(matches!(result, Err(TaskRuntimeError::Identity)));
    assert!(
        harness.fixture.join("alive").exists(),
        "the foreign container was never removed"
    );
}

/// Every recorded fixture CLI invocation, in call order.
#[cfg(unix)]
fn recorded_calls(fixture: &Path) -> Vec<Vec<String>> {
    (0..)
        .map(|index| read_call(fixture, index))
        .take_while(|call| !call.is_empty())
        .collect()
}

/// A created container whose pin the recreate lineage has moved past: the
/// returned identity names the superseded generation `"c" * 64` while the
/// preparation's current pin stays `"b" * 64`. The preparation is returned so
/// the caller keeps its strong pin alive for the duration of the deletion.
#[cfg(unix)]
async fn superseded_predecessor(
    harness: &aiperf_eval::docker::task_fixture::Harness,
    canonical: &Path,
    workspace: &Path,
) -> (PreparedTaskOpen, OwnedTaskIdentity) {
    let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
    spec.workspace = Some((workspace.to_path_buf(), "/work".to_owned()));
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
        canonical,
        "t1",
    );
    let created = harness.mechanism.create(&prepared).await.expect("created");
    assert_eq!(created.identity.generation, "b".repeat(64));
    let predecessor = OwnedTaskIdentity {
        generation: "c".repeat(64),
        ..created.identity
    };
    (prepared, predecessor)
}

/// The superseded-generation branch of `delete`: an earlier generation of the
/// recreate lineage is removed by its exact ID under the ownership label, the
/// absence is proven by a post-removal query, and the current generation is
/// never touched.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn delete_removes_a_superseded_generation_by_its_exact_owned_id() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    let (_prepared, predecessor) =
        superseded_predecessor(&harness, &canonical, workspace.path()).await;
    let calls_before = recorded_calls(&harness.fixture).len();
    // The daemon now answers for the superseded generation: same ownership
    // label, exact ID.
    write_record(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &predecessor.generation,
        &format!("sha256:{}", "a".repeat(64)),
        &canonical,
        "t1",
    );
    let deleted = harness
        .mechanism
        .delete(&predecessor)
        .await
        .expect("a superseded owned generation is deleted");
    assert!(deleted.is_absent);
    let calls = recorded_calls(&harness.fixture);
    let delete_calls = &calls[calls_before..];
    let inspect = |generation: &str| {
        vec![
            "container".to_owned(),
            "inspect".to_owned(),
            "--format".to_owned(),
            "{{json .}}".to_owned(),
            generation.to_owned(),
        ]
    };
    assert_eq!(
        delete_calls,
        [
            inspect(&predecessor.generation),
            vec![
                "rm".to_owned(),
                "--force".to_owned(),
                "--volumes".to_owned(),
                predecessor.generation.clone(),
            ],
            inspect(&predecessor.generation),
        ],
        "ownership proof, exact-ID removal, then the absence re-query"
    );
    assert!(
        !calls
            .iter()
            .any(|call| call.first().is_some_and(|verb| verb == "rm")
                && call.iter().any(|argument| *argument == "b".repeat(64))),
        "the current generation was never removed"
    );
    assert!(!harness.fixture.join("alive").exists());
}

/// A superseded generation id that now answers with a foreign owner is never
/// removed: neither a different ownership label nor a different container ID
/// under the queried address earns a removal.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn delete_never_removes_a_foreign_superseded_occupant() {
    for (label, id) in [("other-task", "c".repeat(64)), ("t1", "d".repeat(64))] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        let workspace = tempfile::tempdir().expect("workspace");
        let canonical = std::fs::canonicalize(workspace.path()).unwrap();
        let (_prepared, predecessor) =
            superseded_predecessor(&harness, &canonical, workspace.path()).await;
        // The queried address answers with this record; the fixture serves it
        // for the `record-id` address.
        write_record(
            &harness.fixture,
            "aiperf-task-runlab1-t1",
            &id,
            &format!("sha256:{}", "a".repeat(64)),
            &canonical,
            label,
        );
        std::fs::write(harness.fixture.join("record-id"), &predecessor.generation).unwrap();
        let result = harness.mechanism.delete(&predecessor).await;
        assert!(
            matches!(result, Err(TaskRuntimeError::Identity)),
            "label {label} id {id}: {result:?}"
        );
        assert!(
            !recorded_calls(&harness.fixture)
                .iter()
                .any(|call| call.first().is_some_and(|verb| verb == "rm")),
            "label {label} id {id}: a foreign occupant is never removed"
        );
        assert!(harness.fixture.join("alive").exists());
    }
}

/// A superseded identity is only deleted when the mechanism's own preparation
/// for that task vouches for it: an unknown task, or a resource/site/container
/// that differs from the preparation, is refused before any daemon call, even
/// when the daemon would happily answer for the superseded generation.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn delete_refuses_a_superseded_identity_its_preparation_does_not_own() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    let (_prepared, predecessor) =
        superseded_predecessor(&harness, &canonical, workspace.path()).await;
    // The daemon would answer for the superseded generation as an owned one.
    write_record(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &predecessor.generation,
        &format!("sha256:{}", "a".repeat(64)),
        &canonical,
        "t1",
    );
    let calls_before = recorded_calls(&harness.fixture).len();
    let forged: [(&str, OwnedTaskIdentity); 4] = [
        (
            "unknown task",
            OwnedTaskIdentity {
                task_id: "never-prepared".to_owned(),
                ..predecessor.clone()
            },
        ),
        (
            "different resource",
            OwnedTaskIdentity {
                resource: "aiperf-task-runlab1-other".to_owned(),
                ..predecessor.clone()
            },
        ),
        (
            "different site",
            OwnedTaskIdentity {
                site: "another-daemon".to_owned(),
                ..predecessor.clone()
            },
        ),
        (
            "different image",
            OwnedTaskIdentity {
                image: format!("sha256:{}", "9".repeat(64)),
                ..predecessor.clone()
            },
        ),
    ];
    for (reason, identity) in forged {
        let result = harness.mechanism.delete(&identity).await;
        assert!(
            matches!(result, Err(TaskRuntimeError::Identity)),
            "{reason}: {result:?}"
        );
    }
    assert_eq!(
        recorded_calls(&harness.fixture).len(),
        calls_before,
        "a refused identity never reaches the daemon"
    );
    assert!(harness.fixture.join("alive").exists());
}

/// A superseded generation the daemon no longer knows is already absent: it
/// is reported absent without any removal being issued.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn delete_reports_an_already_absent_superseded_generation_without_removal() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    let (_prepared, predecessor) =
        superseded_predecessor(&harness, &canonical, workspace.path()).await;
    // The fixture answers only for the current generation, so the predecessor
    // query reports "No such container".
    let deleted = harness
        .mechanism
        .delete(&predecessor)
        .await
        .expect("an absent predecessor is already deleted");
    assert!(deleted.is_absent);
    assert!(
        !recorded_calls(&harness.fixture)
            .iter()
            .any(|call| call.first().is_some_and(|verb| verb == "rm")),
        "nothing was removed"
    );
    assert!(harness.fixture.join("alive").exists());
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn workspace_less_create_stages_and_releases_environment_authority() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let spec = spec(&format!("sha256:{}", "a".repeat(64)));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &format!("sha256:{}", "a".repeat(64)),
        "t1",
    );
    let created = harness.mechanism.create(&prepared).await.expect("created");
    assert!(created.is_ready);
    // calls: 0 create, 1 start, 2 observe inspect (admission is pure).
    let create = read_call(&harness.fixture, 0);
    assert!(
        !create.iter().any(|argument| argument == "--tmpfs"),
        "no workspace alias, no mask: {create:?}"
    );
    let mount = create
        .iter()
        .find(|argument| argument.starts_with("type=bind,source="))
        .expect("authority mount");
    let authority_source = mount
        .strip_prefix("type=bind,source=")
        .and_then(|rest| rest.strip_suffix(",target=/aiperf-command-authority,readonly"))
        .expect("authority mount shape");
    let staging_root = Path::new(authority_source)
        .parent()
        .expect("staging root")
        .to_path_buf();
    assert!(
        staging_root.exists(),
        "environment-owned staging exists while the container does"
    );
    let deleted = harness
        .mechanism
        .delete(&created.identity)
        .await
        .expect("deleted");
    assert!(deleted.is_absent);
    assert!(
        !staging_root.exists(),
        "environment-owned staging was released with the proven deletion"
    );
}

/// Raw defaults retain daemon/image precedence and explicit HOME, without
/// applying the first authored overlay owned by the shared window admission.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn command_context_base_preserves_daemon_and_image_defaults() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
    spec.environment = BTreeMap::from([
        ("B".to_owned(), "new".to_owned()),
        ("PATH".to_owned(), "/mine".to_owned()),
    ]);
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &format!("sha256:{}", "a".repeat(64)),
        "t1",
    );
    write_record_config(
        &harness.fixture,
        r#"{"User":"agent","Hostname":"abc123def456","Env":["A=1","B=old","PATH=/custom","HOME=/image-home"]}"#,
    );
    let created = harness.mechanism.create(&prepared).await.expect("created");
    let context = harness
        .mechanism
        .command_context_base(&created.identity)
        .await
        .expect("context resolution");
    assert_eq!(context.user, TaskUserResolution::Lookup("agent".to_owned()));
    assert_eq!(context.cwd, "/");
    assert_eq!(
        context.environment,
        BTreeMap::from([
            ("A".to_owned(), "1".to_owned()),
            ("B".to_owned(), "old".to_owned()),
            ("HOME".to_owned(), "/image-home".to_owned()),
            ("HOSTNAME".to_owned(), "abc123def456".to_owned()),
            ("PATH".to_owned(), "/custom".to_owned()),
        ]),
        "daemon defaults, then Config.Env; authored exec overlays stay window-local"
    );
    assert_eq!(context.home_policy, TaskHomePolicy::ResolvedUserDefault);
}

#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn command_context_base_uses_image_cwd_without_first_window_overlays() {
    for tag_change in ["unchanged-id", "retargeted-tag", "removed-tag"] {
        let Some(harness) = harness(RealClock::new()) else {
            return;
        };
        let image = if tag_change == "unchanged-id" {
            format!("sha256:{}", "a".repeat(64))
        } else {
            "local:latest".into()
        };
        let mut spec = spec(&image);
        spec.user = Some("first-user".to_owned());
        spec.environment = BTreeMap::from([("FIRST_ONLY".to_owned(), "first".to_owned())]);
        let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
        let prepared = harness
            .mechanism
            .qualify_preparation(&prepared, None)
            .await
            .expect("qualified original provider");
        write_record_template(
            &harness.fixture,
            "aiperf-task-runlab1-t1",
            &"b".repeat(64),
            &spec.image,
            "t1",
        );
        write_record_config(
            &harness.fixture,
            r#"{"User":"image-user","Hostname":"abc123def456","Env":["IMAGE_ONLY=image"],"WorkingDir":"/work"}"#,
        );
        std::fs::write(
            harness.fixture.join("image-config.json"),
            r#"{"User":"image-user","Env":["IMAGE_ONLY=image"],"WorkingDir":"/image"}"#,
        )
        .expect("image config");
        std::fs::write(harness.fixture.join("tag-address"), &spec.image).expect("tag address");
        std::fs::copy(
            harness.fixture.join("image-config.json"),
            harness.fixture.join("tag-config.json"),
        )
        .expect("original tag config");
        let created = harness.mechanism.create(&prepared).await.expect("created");
        if tag_change == "retargeted-tag" {
            std::fs::write(
                harness.fixture.join("tag-config.json"),
                r#"{"User":"other","Env":[],"WorkingDir":"/replacement"}"#,
            )
            .expect("retarget tag");
        } else if tag_change == "removed-tag" {
            std::fs::remove_file(harness.fixture.join("tag-config.json")).expect("remove tag");
        }
        let baseline = harness
            .mechanism
            .baseline_context(&created.identity)
            .await
            .expect("baseline");
        assert_eq!(baseline.cwd, "/work");
        let context = harness
            .mechanism
            .command_context_base(&created.identity)
            .await
            .expect("command defaults");
        assert_eq!(context.cwd, "/image", "{tag_change}");
        assert_eq!(
            context.user,
            TaskUserResolution::Lookup("image-user".to_owned())
        );
        assert_eq!(
            context.environment.get("IMAGE_ONLY").map(String::as_str),
            Some("image")
        );
        assert!(!context.environment.contains_key("FIRST_ONLY"));
        assert!(!context.environment.contains_key("HOME"));
        assert_eq!(context.home_policy, TaskHomePolicy::ResolvedUserDefault);
        let count = std::fs::read_to_string(harness.fixture.join("counter")).expect("counter");
        let image_lookup = read_call(&harness.fixture, count.trim().parse::<usize>().unwrap() - 1);
        let resolved_image = std::fs::read_to_string(harness.fixture.join("image-id")).unwrap();
        assert_eq!(
            image_lookup,
            [
                "image",
                "inspect",
                "--format",
                "{{json .Config}}",
                resolved_image.as_str()
            ]
        );
        std::fs::remove_file(harness.fixture.join("image-config.json")).expect("remove config");
        let cached = harness
            .mechanism
            .command_context_base(&created.identity)
            .await
            .expect("cached defaults");
        assert_eq!(cached.cwd, "/image");
        let mut foreign = created.identity.clone();
        foreign.generation = "c".repeat(64);
        assert!(matches!(
            harness.mechanism.command_context_base(&foreign).await,
            Err(TaskRuntimeError::Identity)
        ));
        let mut unpinned = created.identity.clone();
        unpinned.generation.clear();
        assert!(matches!(
            harness.mechanism.command_context_base(&unpinned).await,
            Err(TaskRuntimeError::Identity)
        ));
        assert_eq!(
            std::fs::read_to_string(harness.fixture.join("counter")).expect("counter"),
            count
        );

        let record_path = harness.fixture.join("record.json");
        let mut record: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&record_path).unwrap()).unwrap();
        record["Image"] = serde_json::Value::String(format!("sha256:{}", "c".repeat(64)));
        std::fs::write(&record_path, serde_json::to_vec(&record).unwrap()).unwrap();
        assert!(matches!(
            harness.mechanism.inspect(&created.identity).await,
            Err(TaskRuntimeError::Identity)
        ));
    }
}

/// With no configured PATH or HOME, the context carries the daemon's default
/// PATH and no HOME at all: an absent HOME follows each resolved phase user
/// (`ResolvedUserDefault`), never the helper's ambient root environment.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn command_context_base_defaults_path_and_leaves_home_absent() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let spec = spec(&format!("sha256:{}", "a".repeat(64)));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &spec.image,
        "t1",
    );
    write_record_config(
        &harness.fixture,
        r#"{"User":"","Hostname":"cafe0123beef","Env":[]}"#,
    );
    let created = harness.mechanism.create(&prepared).await.expect("created");
    let context = harness
        .mechanism
        .command_context_base(&created.identity)
        .await
        .expect("context resolution");
    assert_eq!(context.user, TaskUserResolution::BackendDefault);
    assert_eq!(
        context.environment.get("PATH").map(String::as_str),
        Some(DEFAULT_ENV_PATH),
        "the daemon's default PATH applies when the image sets none"
    );
    assert_eq!(
        context.environment.get("HOSTNAME").map(String::as_str),
        Some("cafe0123beef")
    );
    assert!(
        !context.environment.contains_key("HOME"),
        "an absent HOME follows the resolved user"
    );
}

/// Post-ready context answers only for the exact pinned generation: a stale
/// or foreign identity refuses before any daemon read, an unpinned identity
/// refuses outright, and a vanished generation is an identity failure, never
/// a clean absence.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn command_context_base_addresses_only_the_pinned_generation() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let spec = spec(&format!("sha256:{}", "a".repeat(64)));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &spec.image,
        "t1",
    );
    write_record_config(&harness.fixture, r#"{"User":"","Env":[]}"#);
    let created = harness.mechanism.create(&prepared).await.expect("created");
    // calls so far: 0 create, 1 start, 2 observe inspect.
    let mut foreign = created.identity.clone();
    foreign.generation = "c".repeat(64);
    let result = harness.mechanism.command_context_base(&foreign).await;
    assert!(matches!(result, Err(TaskRuntimeError::Identity)));
    let mut unpinned = created.identity.clone();
    unpinned.generation = String::new();
    let result = harness.mechanism.command_context_base(&unpinned).await;
    assert!(matches!(result, Err(TaskRuntimeError::Identity)));
    assert!(
        !harness.fixture.join("calls").join("3").exists(),
        "identity refusals performed no daemon reads"
    );
    // The exact generation vanishing post-ready is an identity failure, and
    // custody still owns the compensation.
    let deleted = harness
        .mechanism
        .delete(&created.identity)
        .await
        .expect("deleted");
    assert!(deleted.is_absent);
    let result = harness
        .mechanism
        .command_context_base(&created.identity)
        .await;
    assert!(matches!(result, Err(TaskRuntimeError::Identity)));
}

/// A materialized config the daemon cannot render as the expected document
/// refuses as transport; custody still owns the created target.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn command_context_base_refuses_an_unreadable_container_config() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let spec = spec(&format!("sha256:{}", "a".repeat(64)));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &spec.image,
        "t1",
    );
    write_record_config(&harness.fixture, "not json");
    let created = harness.mechanism.create(&prepared).await.expect("created");
    let result = harness
        .mechanism
        .command_context_base(&created.identity)
        .await;
    assert!(matches!(result, Err(TaskRuntimeError::Transport)));
    let deleted = harness
        .mechanism
        .delete(&created.identity)
        .await
        .expect("deleted");
    assert!(deleted.is_absent);
}

/// The post-ready context read is fully async: a stalled config inspection
/// neither blocks a sibling operation nor outlives the caller's deadline —
/// the dropped future's `kill_on_drop` retires the stalled CLI client.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn command_context_base_never_blocks_sibling_progress() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let spec = spec(&format!("sha256:{}", "a".repeat(64)));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &spec.image,
        "t1",
    );
    write_record_config(&harness.fixture, r#"{"User":"","Env":[]}"#);
    std::fs::write(harness.fixture.join("stall-config-inspect"), "").expect("stall marker");
    tokio::task::LocalSet::new()
        .run_until(async {
            let created = harness.mechanism.create(&prepared).await.expect("created");
            let mut stalled = Box::pin(harness.mechanism.command_context_base(&created.identity));
            // A sibling full inspection completes while the config read
            // stalls: the worker thread is never parked on the daemon.
            tokio::select! {
                biased;
                _ = &mut stalled => panic!("the stalled config inspection completed"),
                observed = harness.mechanism.inspect(&created.identity) => {
                    assert!(observed.expect("sibling inspect").is_ready);
                }
            }
            drop(stalled);
            // The caller's deadline bounds the stall.
            let clock = harness.mechanism.clock_for_probe();
            let bounded = timeout(
                &clock,
                1,
                harness.mechanism.command_context_base(&created.identity),
            );
            assert!(
                bounded.await.is_err(),
                "the caller's deadline bounds a stalled inspection"
            );
            harness
                .mechanism
                .delete(&created.identity)
                .await
                .expect("deleted");
        })
        .await;
}

/// The current-identity helper mode omits the forced `--user` and carries
/// the fixed `identity-v2` argv at the exact pinned generation, attached
/// without a per-open inspect pair exactly like command framing.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn helper_stream_current_identity_omits_the_forced_user() {
    let Some(harness) = harness(RealClock::new()) else {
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
    tokio::task::LocalSet::new()
        .run_until(async {
            let created = harness.mechanism.create(&prepared).await.expect("created");
            let mut transport = harness
                .mechanism
                .open_helper_stream(&created.identity, HelperMode::CurrentIdentityV2)
                .await
                .expect("helper stream");
            // The echo proves the exec recorder completed (the child reached
            // `exec cat`), so the exact pair is asserted after it —
            // unordered, with no wait.
            let mut encoded = Vec::new();
            task_protocol::write_frame(&mut encoded, FrameKind::Stdout, b"ping").expect("frame");
            transport.input.write_all(&encoded).await.expect("write");
            transport.input.flush().await.expect("flush");
            let mut echo = vec![0u8; encoded.len()];
            transport.output.read_exact(&mut echo).await.expect("echo");
            assert_eq!(echo, encoded);
            // calls: 0 create, 1 start, 2 observe inspect, 3 exec — the open
            // rides no pre/post-attach inspect pair, as for command framing.
            let id = "b".repeat(64);
            let expected_exec = [
                "exec",
                "-i",
                id.as_str(),
                "/aiperf-command-authority/command-authority",
                "identity-v2",
            ];
            assert_eq!(
                read_call(&harness.fixture, 3),
                expected_exec,
                "the identity observation never forces a user and carries the \
                 fixed mode"
            );
            assert!(
                !harness.fixture.join("calls").join("4").exists(),
                "no inspect pair rides a cleanly opened helper stream"
            );
            drop(transport.input);
            let status = transport.completion.await.expect("completion");
            assert!(status.is_success);
            drop(transport.custody);
        })
        .await;
}

/// Test-only mechanism wrapper for the native proof: delegates every port to
/// the real Docker mechanism and inserts the owned post-create
/// account-database mutation between the genuine create and the factory's
/// post-ready context resolution. The daemon caches the container's initial
/// OCI identity at create, so the cached default and an explicit
/// re-resolution must disagree after the mutation.
#[cfg(unix)]
struct NativeMutatingMechanism {
    inner: Rc<DockerTaskMechanism>,
}

#[cfg(unix)]
impl NativeMutatingMechanism {
    /// Mutates the container's live account databases: root's primary gid
    /// becomes 4321 and its group membership moves from 5678 to 8888. Bound
    /// to the owned fixture image's known initial rows. Blocking is
    /// acceptable here: the opt-in native proof drives the real daemon
    /// sequentially.
    fn mutate_accounts(container: &str) -> Result<(), TaskRuntimeError> {
        let output = std::process::Command::new("docker")
            .arg("exec")
            .arg(container)
            .args([
                "sh",
                "-c",
                "sed -i 's|^root:x:0:1234:|root:x:0:4321:|' /etc/passwd \
                 && sed -i 's|5678:root|5678:|' /etc/group \
                 && echo 'mutated:x:8888:root' >> /etc/group",
            ])
            .stdin(Stdio::null())
            .output()
            .map_err(|_| TaskRuntimeError::Transport)?;
        if output.status.success() {
            Ok(())
        } else {
            Err(TaskRuntimeError::Transport)
        }
    }
}

#[cfg(unix)]
impl TaskMechanism for NativeMutatingMechanism {
    fn admit(
        &self,
        request: TaskAdmissionRequest<'_>,
    ) -> Result<PreparedTaskOpen, TaskRuntimeError> {
        self.inner.admit(request)
    }

    fn qualify_preparation<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
        scope: Option<&'a crate::execution::task_custody::recording::TaskResourceAdmissionScope>,
    ) -> LocalBoxFuture<'a, Result<PreparedTaskOpen, TaskRuntimeError>> {
        self.inner.qualify_preparation(open, scope)
    }

    fn retire_preparation(
        &self,
        retirement: TaskPreparationRetirement,
    ) -> Result<(), TaskRuntimeError> {
        self.inner.retire_preparation(retirement)
    }

    fn create<'a>(
        &'a self,
        open: &'a PreparedTaskOpen,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        Box::pin(async move {
            let created = self.inner.create(open).await?;
            Self::mutate_accounts(&created.identity.generation)?;
            Ok(created)
        })
    }

    fn inspect<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TargetObservation, TaskRuntimeError>> {
        self.inner.inspect(target)
    }

    fn path_protections(
        &self,
        target: &OwnedTaskIdentity,
    ) -> Result<TaskPathProtections, TaskRuntimeError> {
        self.inner.path_protections(target)
    }

    fn command_context_base<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<TaskContextRequest, TaskRuntimeError>> {
        self.inner.command_context_base(target)
    }

    fn open_helper_stream<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
        mode: HelperMode,
    ) -> LocalBoxFuture<'a, Result<HelperTransport, TaskRuntimeError>> {
        self.inner.open_helper_stream(target, mode)
    }

    fn delete<'a>(
        &'a self,
        target: &'a OwnedTaskIdentity,
    ) -> LocalBoxFuture<'a, Result<DeletionObservation, TaskRuntimeError>> {
        self.inner.delete(target)
    }
}

/// Native daemon integration proof (opt-in): the shared factory opens a task
/// whose backend-default context preserves the daemon's cached initial exec
/// credentials, while a later explicit phase-user lookup re-resolves the
/// container's live passwd/group databases.
///
/// Requires a real Docker daemon and the owned custom-root fixture image
/// (root's passwd row carries primary gid 1234 and supplementary group 5678;
/// `Config.User` is empty), named by `AIPERF_EVAL_DOCKER_NATIVE_IMAGE`. The
/// delegating mechanism mutates the container's databases between the genuine
/// create and the factory's post-ready context resolution (root gid 4321,
/// membership moved from 5678 to 8888). The proof then holds the shared
/// runtime to the daemon contract: the opened task's command context —
/// resolved through the current-identity helper mode with no `--user` — keeps
/// the cached initial identity (uid 0, gid 1234, supplementary 5678), while
/// the shared explicit `resolve_user("0")` re-resolves the mutated databases
/// (gid 4321, supplementary 8888), and a physical Harness command runs under
/// the cached identity. The guard and reaper own cleanup on every assertion
/// path: assertion unwinds are caught inside the LocalSet, the reaper is
/// drained, and only then the panic resumes.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
#[ignore = "native daemon proof; set AIPERF_EVAL_DOCKER_NATIVE_IMAGE to the owned fixture image"]
async fn native_backend_default_identity_survives_account_mutation() {
    assert!(
        authority_or_skip(),
        "native proof requires the built helper"
    );
    let image = std::env::var("AIPERF_EVAL_DOCKER_NATIVE_IMAGE")
        .expect("native proof requires the owned fixture image");
    // Authority staging must use a path shared with the daemon. The proof
    // runner sets AIPERF_EVAL_MATERIAL_ROOT when TMPDIR is process-local;
    // the shared factory and reaper own every created resource below.
    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    tokio::task::LocalSet::new()
        .run_until(async move {
            let reaper = aiperf_workloads::agent::api::environment::EnvironmentReaper::new(
                clock.clone(),
                16,
                5_000_000_000,
            );
            // A unique owned label scoped to this test process; the exact
            // generation is proven at close, never a broad label sweep.
            let label = aiperf_workloads::agent::api::environment::EnvLabel::new(format!(
                "native-identity-{}",
                std::process::id()
            ))
            .expect("valid label");
            let mechanism = Rc::new(NativeMutatingMechanism {
                inner: Rc::new(
                    DockerTaskMechanism::new(clock.clone())
                        .expect("authority present on this build"),
                ),
            });
            let factory = crate::execution::task_runtime::EvalTaskFactory::new(mechanism);
            let prepared = factory
                .admit(TaskAdmissionRequest {
                    source_install: None,
                    topology: None,
                    spec: &spec(&image),
                    label: &label,
                    task_id: "native-default",
                    role: TaskRole::Agent,
                    execution: None,
                })
                .expect("the custom-root image admits with an empty Config.User");
            assert!(prepared.inputs.user.is_none());
            let proof_reaper = reaper.clone();
            let proof_clock = clock.clone();
            let proof = tokio::task::spawn_local(async move {
                let provision = crate::execution::Deadline::from_timeout(
                    proof_clock.clone(),
                    std::time::Duration::from_secs(120),
                );
                let opened = factory
                    .open_task(
                        &prepared,
                        aiperf_workloads::agent::api::environment::EnvironmentOpenContext {
                            reaper: &proof_reaper,
                            clock: &proof_clock,
                            label: &label,
                            agent_deadline: None,
                        },
                        crate::execution::task_runtime::OpenTaskBudget::CurrentV1(provision),
                    )
                    .await
                    .expect("open");
                // Independent-custody evidence: report the exact generation
                // this proof opened so a rerun's cleanup is externally
                // verifiable by literal container ID, never a label sweep.
                let id = opened.task.identity().generation.clone();
                eprintln!("native-proof-opened-generation={id}");
                // The cached initial identity, observed through the shared
                // current-identity resolution after the live mutation.
                let context = opened.task.command_context().expect("context").clone();
                assert_eq!(context.uid, 0);
                assert_eq!(
                    context.gid, 1234,
                    "the cached initial identity survives the live passwd mutation"
                );
                assert!(context.groups.contains(&5678));
                assert!(!context.groups.contains(&4321));
                assert_eq!(
                    context.environment.get("HOME").map(String::as_str),
                    Some("/root"),
                    "an absent HOME follows the resolved user's passwd entry"
                );
                // Raw daemon parity against the pinned container's actual
                // config: the image sets no user, the context's HOSTNAME is
                // the actual 12-ID hostname, its PATH is the image's or the
                // daemon default, and the raw config carries no HOME (the
                // context's HOME above is the derived value).
                let probe = std::process::Command::new("docker")
                    .args(["container", "inspect", "--format", "{{json .Config}}", &id])
                    .stdin(Stdio::null())
                    .output()
                    .expect("native inspect spawns");
                assert!(probe.status.success());
                let probed = parse_container_config(&probe.stdout).expect("probe config");
                assert_eq!(probed.user, "");
                assert_eq!(probed.hostname, id[..12], "the actual container short ID");
                assert_eq!(
                    context.environment.get("HOSTNAME").map(String::as_str),
                    Some(probed.hostname.as_str())
                );
                let expected_path = probed
                    .environment
                    .get("PATH")
                    .map(String::as_str)
                    .unwrap_or(DEFAULT_ENV_PATH);
                assert_eq!(
                    context.environment.get("PATH").map(String::as_str),
                    Some(expected_path)
                );
                assert!(
                    !probed.environment.contains_key("HOME"),
                    "the raw config carries no HOME; the context's HOME is derived"
                );
                // The raw kernel supplementary set, observed directly:
                // `id -G` unions the primary gid in and would mask a dropped
                // supplementary entry, so compare `os.getgroups()` against
                // the resolved context's groups exactly.
                let raw_groups = |user: Option<&str>| -> Vec<u32> {
                    let mut exec = std::process::Command::new("docker");
                    exec.arg("exec");
                    if let Some(user) = user {
                        exec.arg("--user").arg(user);
                    }
                    let output = exec
                        .arg(&id)
                        .args([
                            "python3",
                            "-c",
                            "import os; print(\" \".join(map(str, sorted(os.getgroups()))))",
                        ])
                        .stdin(Stdio::null())
                        .output()
                        .expect("raw group observation spawns");
                    assert!(
                        output.status.success(),
                        "raw group observation failed: {}",
                        String::from_utf8_lossy(&output.stderr)
                    );
                    String::from_utf8(output.stdout)
                        .expect("utf8 groups")
                        .split_whitespace()
                        .map(|group| group.parse::<u32>().expect("numeric group"))
                        .collect()
                };
                let mut context_groups = context.groups.clone();
                context_groups.sort();
                assert_eq!(
                    raw_groups(None),
                    context_groups,
                    "the cached default's kernel supplementary groups"
                );
                let deadline = crate::execution::Deadline::from_timeout(
                    proof_clock.clone(),
                    std::time::Duration::from_secs(30),
                );
                // The shared explicit lookup re-resolves the mutated databases.
                let resolved = opened
                    .task
                    .resolve_user("0", &deadline)
                    .await
                    .expect("explicit re-resolution");
                assert_eq!(resolved.uid, 0);
                assert_eq!(resolved.gid, 4321);
                assert!(resolved.groups.contains(&8888));
                assert!(!resolved.groups.contains(&5678));
                let mut resolved_groups = resolved.groups.clone();
                resolved_groups.sort();
                assert_eq!(
                    raw_groups(Some("0")),
                    resolved_groups,
                    "the explicit lookup's kernel supplementary groups"
                );
                // A physical Harness command runs under the cached default
                // identity through the shared framed command path.
                let command = opened
                    .task
                    .command(
                        crate::model::wire::task::protocol::CommandPurpose::Harness,
                        vec![
                            "sh".into(),
                            "-c".into(),
                            "id -u; id -g; id -G; python3 -c 'import os; print(\" \".join(map(str, sorted(os.getgroups()))))'"
                                .into(),
                        ],
                    )
                    .expect("command");
                let mut session = opened.task.start(command, &deadline).await.expect("start");
                let observed = session
                    .observe(std::time::Duration::from_secs(30))
                    .await
                    .expect("observe");
                assert!(
                    matches!(
                        observed.state,
                        crate::model::wire::task::runtime::CommandState::Exited { exit_code: 0 }
                    ),
                    "command state {:?}, stderr {}",
                    observed.state,
                    String::from_utf8_lossy(&observed.stderr)
                );
                let stdout = String::from_utf8_lossy(&observed.stdout).into_owned();
                let lines: Vec<&str> = stdout.lines().collect();
                assert_eq!(lines.first(), Some(&"0"));
                assert_eq!(lines.get(1), Some(&"1234"));
                assert!(
                    lines.get(2).is_some_and(|groups| groups
                        .split_whitespace()
                        .any(|group| group == "5678"))
                );
                let physical_groups: Vec<u32> = lines
                    .get(3)
                    .expect("raw group line")
                    .split_whitespace()
                    .map(|group| group.parse::<u32>().expect("numeric group"))
                    .collect();
                assert_eq!(
                    physical_groups, context_groups,
                    "the physical command's kernel supplementary groups"
                );
                session
                    .settle(std::time::Duration::from_secs(5))
                    .await
                    .expect("settle");
                opened.guard.close().await.expect("close");
                eprintln!("native-proof-closed-generation={id}");
            });
            let result = proof.await;
            // The reaper owns every dropped or queued guard; drain before any
            // unwind resumes.
            reaper.drain().await;
            assert_eq!(reaper.leaked_environments(), 0, "no environment leaked");
            match result {
                Ok(()) => {}
                Err(error) => match error.try_into_panic() {
                    Ok(payload) => std::panic::resume_unwind(payload),
                    Err(_) => panic!("proof task cancelled unexpectedly"),
                },
            }
        })
        .await;
}

/// A `docker restart` keeps the container ID: the pinned exec target is
/// re-bound to the moved start generation (and the transition is surfaced for
/// custody evidence), a stopped mid-restart observation is not an identity
/// loss, and a recreated container with a new ID still fails closed.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn restarted_container_rebinds_and_recreate_re_resolves_through_ownership() {
    use crate::execution::task_runtime::TaskMechanism as _;
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
    spec.workspace = Some((workspace.path().to_path_buf(), "/work".to_owned()));
    let prepared = admit(&harness.mechanism, &spec, "t1").expect("admitted");
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    write_record(
        &harness.fixture,
        "aiperf-task-runlab1-t1",
        &"b".repeat(64),
        &format!("sha256:{}", "a".repeat(64)),
        &canonical,
        "t1",
    );
    let created = harness.mechanism.create(&prepared).await.expect("created");
    assert!(created.is_ready);
    assert_eq!(created.restart, None);
    let patch_record = |from: &str, to: &str| {
        let path = harness.fixture.join("record.json");
        let record = std::fs::read_to_string(&path).unwrap();
        let patched = record.replacen(from, to, 1);
        assert_ne!(patched, record);
        std::fs::write(&path, patched).unwrap();
    };
    // The restart moves the start generation under the unchanged ID/image.
    patch_record(
        "\"StartedAt\":\"2026-10-23T00:00:00Z\"",
        "\"StartedAt\":\"2026-10-23T01:00:00Z\"",
    );
    patch_record("\"RestartCount\":0", "\"RestartCount\":1");
    let followed = harness
        .mechanism
        .inspect(&created.identity)
        .await
        .expect("restart followed");
    assert!(followed.is_ready);
    assert_eq!(followed.identity, created.identity);
    let transition = followed.restart.expect("transition evidence");
    assert_eq!(transition.previous_started_at, "2026-10-23T00:00:00Z");
    assert_eq!(transition.observed_started_at, "2026-10-23T01:00:00Z");
    assert_eq!(transition.previous_restart_count, 0);
    assert_eq!(transition.observed_restart_count, 1);
    // A steady-state revalidation emits no further transition.
    let steady = harness
        .mechanism
        .inspect(&created.identity)
        .await
        .expect("steady");
    assert_eq!(steady.restart, None);
    // The exec target pins the unchanged container ID: a helper stream still
    // attaches to the restarted container (the fixture execs `cat`).
    tokio::task::LocalSet::new()
        .run_until(async {
            let stream = harness
                .mechanism
                .open_helper_stream(
                    &created.identity,
                    crate::model::wire::task::runtime::HelperMode::CommandV2,
                )
                .await
                .expect("exec re-binds the restarted generation");
            drop(stream);
        })
        .await;
    // A stopped mid-restart container is not ready but is not identity loss.
    patch_record("\"Running\":true", "\"Running\":false");
    let stopped = harness
        .mechanism
        .inspect(&created.identity)
        .await
        .expect("stopped observation");
    assert!(!stopped.is_ready);
    assert_eq!(stopped.identity, created.identity);
    assert_eq!(stopped.restart, None);
    patch_record("\"Running\":false", "\"Running\":true");
    // A recreated container (new ID under the unchanged name and ownership
    // label) is followed: the exec target re-binds to the new generation and
    // the transition records both generations and both resolved digests.
    let recreated_id = "c".repeat(64);
    patch_record(
        &format!("\"Id\":\"{}\"", "b".repeat(64)),
        &format!("\"Id\":\"{recreated_id}\""),
    );
    let recreated = harness
        .mechanism
        .inspect(&created.identity)
        .await
        .expect("recreate followed");
    assert!(recreated.is_ready);
    assert_eq!(recreated.identity.generation, recreated_id);
    let transition = recreated.recreate.expect("recreate evidence");
    assert_eq!(transition.previous_identity, created.identity);
    assert_eq!(transition.observed_started_at, "2026-10-23T01:00:00Z");
    // A steady-state revalidation emits no further transition.
    let steady = harness
        .mechanism
        .inspect(&recreated.identity)
        .await
        .expect("steady after recreate");
    assert_eq!(steady.restart, None);
    assert_eq!(steady.recreate, None);
    assert_eq!(steady.identity, recreated.identity);
    // The recreate left the old ID mapped to the live record, so the old
    // generation was NOT proven retired: the transition must say so.
    assert!(!transition.previous_generation_retired);
    // A recreate whose replacement changes the bind-mount set fails closed
    // (mounts are fixed at create, so a changed set means different content).
    patch_record(
        &format!("\"Id\":\"{}\"", recreated_id),
        &format!("\"Id\":\"{}\"", "d".repeat(64)),
    );
    patch_record(
        &format!("\"Destination\":\"{}\"", AUTHORITY_TARGET),
        "\"Destination\":\"/elsewhere\"",
    );
    assert!(matches!(
        harness.mechanism.inspect(&recreated.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
    patch_record(
        "\"Destination\":\"/elsewhere\"",
        &format!("\"Destination\":\"{}\"", AUTHORITY_TARGET),
    );
    // A recreate via a different reference resolving to the same digest is a
    // reference-level change and fails closed.
    patch_record(
        "\"Config\":{\"Image\":\"sha256:",
        "\"Config\":{\"Image\":\"other@sha256:",
    );
    assert!(matches!(
        harness.mechanism.inspect(&recreated.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
    patch_record(
        "\"Config\":{\"Image\":\"other@sha256:",
        "\"Config\":{\"Image\":\"sha256:",
    );
    // A foreign squat (ownership label mismatch) still fails closed.
    patch_record(
        &format!("\"{}\":\"t1\"", TASK_LABEL),
        &format!("\"{}\":\"other\"", TASK_LABEL),
    );
    assert!(matches!(
        harness.mechanism.inspect(&recreated.identity).await,
        Err(TaskRuntimeError::Identity)
    ));
}

/// Starts a create against a stalled daemon fixture, drops it mid-call (the open
/// deadline), and returns the prepared task for cleanup.
#[cfg(unix)]
async fn abandon_stalled_create(
    harness: &aiperf_eval::docker::task_fixture::Harness,
    task_id: &str,
) -> PreparedTaskOpen {
    std::fs::write(harness.fixture.join("stall-create"), b"").unwrap();
    let prepared = admit(&harness.mechanism, &spec("sha256:proof"), task_id).unwrap();
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    write_record_template(
        &harness.fixture,
        &format!("aiperf-task-runlab1-{task_id}"),
        &"b".repeat(64),
        "sha256:proof",
        task_id,
    );
    let mut create = harness.mechanism.create(&prepared);
    let started = async {
        while read_call(&harness.fixture, 0).is_empty() {
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    };
    tokio::select! {
        biased;
        () = started => {}
        outcome = &mut create => panic!("a stalled create must not return: {:?}", outcome.err()),
    }
    assert_eq!(read_call(&harness.fixture, 0)[0], "create");
    drop(create);
    prepared
}

/// Killing the Docker client at the open deadline does not prove the daemon
/// dropped the request: one absent inspect must not release the unpinned name.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn abandoned_create_with_an_absent_inspect_is_uncertain_not_released() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let prepared = abandon_stalled_create(&harness, "abandoned").await;
    assert_eq!(
        harness.mechanism.delete(&prepared.identity).await.err(),
        Some(TaskRuntimeError::Uncertain),
        "an absent inspect of an abandoned create is not proof of release"
    );
    // Still unresolved on a repeat: nothing settled the create.
    assert_eq!(
        harness.mechanism.delete(&prepared.identity).await.err(),
        Some(TaskRuntimeError::Uncertain)
    );
}

/// When the abandoned create materializes before close completes, it is settled:
/// the exact ID is removed and a second inspect proves absence.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn abandoned_create_that_materializes_is_removed_by_exact_id() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    let prepared = abandon_stalled_create(&harness, "late").await;
    // The daemon recovers and completes the create after the client was killed.
    let template = std::fs::read_to_string(harness.fixture.join("record-template.json")).unwrap();
    std::fs::write(
        harness.fixture.join("record.json"),
        template.replace("@SOURCE@", "/unused"),
    )
    .unwrap();
    std::fs::write(harness.fixture.join("alive"), b"").unwrap();
    let observation = harness.mechanism.delete(&prepared.identity).await.unwrap();
    assert!(observation.is_absent);
    let removals = (0..16)
        .map(|index| read_call(&harness.fixture, index))
        .filter(|call| call.first().map(String::as_str) == Some("rm"))
        .collect::<Vec<_>>();
    assert_eq!(
        removals,
        [["rm", "--force", "--volumes", &"b".repeat(64)]],
        "the exact container ID is removed, never the name"
    );
}

/// Negative control: a create that returned (even with a refusal) is settled, so
/// an absent inspect still releases.
#[cfg(unix)]
#[tokio::test(flavor = "current_thread")]
async fn a_settled_failed_create_still_releases_on_an_absent_inspect() {
    let Some(harness) = harness(RealClock::new()) else {
        return;
    };
    std::fs::write(harness.fixture.join("create-error"), b"").unwrap();
    let prepared = admit(&harness.mechanism, &spec("sha256:proof"), "refused").unwrap();
    let prepared = harness
        .mechanism
        .qualify_preparation(&prepared, None)
        .await
        .expect("qualified original provider");
    assert!(harness.mechanism.create(&prepared).await.is_err());
    assert!(
        harness
            .mechanism
            .delete(&prepared.identity)
            .await
            .unwrap()
            .is_absent
    );
}
