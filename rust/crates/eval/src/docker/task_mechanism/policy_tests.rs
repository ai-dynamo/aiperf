// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Pure admission, name, identity and materialized-config policy controls.

use super::*;
#[cfg(unix)]
use crate::docker::task_fixture::harness;
#[cfg(unix)]
use crate::model::wire::task::runtime::TaskRole;

pub(super) fn spec(image: &str) -> ResolvedEnvironmentSpec {
    ResolvedEnvironmentSpec {
        image_platform: None,
        accelerators: Default::default(),
        image: image.to_owned(),
        workdir: "/work".to_owned(),
        environment: Default::default(),
        secret_environment: Default::default(),
        network_lease: "none".to_owned(),
        user: None,
        cpus: None,
        memory_bytes: None,
        workspace: None,
    }
}

#[cfg(unix)]
pub(super) fn admit(
    mechanism: &DockerTaskMechanism,
    spec: &ResolvedEnvironmentSpec,
    task_id: &str,
) -> Result<PreparedTaskOpen, TaskRuntimeError> {
    mechanism.admit(TaskAdmissionRequest {
        source_install: None,
        topology: None,
        spec,
        label: &aiperf_workloads::agent::api::environment::EnvLabel::new("runlab1")
            .expect("valid label"),
        task_id,
        role: TaskRole::Agent,
        execution: None,
    })
}

/// The composition source's ordinary facts never claim interactive
/// qualification: with the embedded trusted helper present they report exact
/// Docker startup with agent-protocol support still refused; on degraded
/// builds they refuse rather than guess. Neither arm qualifies a provider.
#[test]
fn docker_source_facts_keep_agent_protocol_refused() {
    match DockerTaskMechanismSource::new().ordinary_runtime_facts() {
        Ok(facts) => {
            assert_eq!(
                facts.backend,
                crate::model::wire::task::runtime::TaskMechanismBackend::Container(
                    crate::model::wire::task::runtime::TaskBackendClass::Docker,
                )
            );
            assert_eq!(
                facts.helper_protocol_version,
                crate::model::wire::task::protocol::VERSION
            );
            assert!(!facts.supports_agent_protocol);
            assert!(facts.startup.is_some());
        }
        Err(TaskRuntimeError::Admission) => assert!(!command_authority_available()),
        Err(error) => panic!("unexpected source-facts refusal: {error:?}"),
    }
}

#[test]
fn millicpu_rendering_matches_the_environment_factory() {
    for (millis, expected) in [
        (1000, "1"),
        (1500, "1.5"),
        (250, "0.25"),
        (1, "0.001"),
        (2000, "2"),
    ] {
        let cpus = aiperf_core::host_probe::cpu::CpuLimit::from_millicores(
            std::num::NonZeroU32::new(millis).unwrap(),
        );
        assert_eq!(cpus.to_string(), expected);
    }
    assert_eq!(
        aiperf_core::host_probe::cpu::CpuLimit::try_from(0.0001)
            .unwrap()
            .to_string(),
        "0.0001"
    );
}

#[test]
fn task_ids_are_bounded_docker_name_tokens() {
    assert!(is_name_token("trial-7.agent"));
    assert!(is_name_token("a_b.c-d"));
    for bad in [
        "",
        "has space",
        "sla/sh",
        "semi;colon",
        "new\nline",
        "colon:sep",
    ] {
        assert!(!is_name_token(bad), "{bad:?} refused");
    }
}

#[test]
fn docker_host_is_redacted_to_scheme_and_host() {
    assert_eq!(redact_docker_host("unix:///var/run/docker.sock"), "unix");
    assert_eq!(
        redact_docker_host("tcp://builder.local:2375"),
        "tcp://builder.local:2375"
    );
    // Userinfo never survives into the site identity.
    assert_eq!(
        redact_docker_host("ssh://builder@host.example"),
        "ssh://host.example"
    );
    assert_eq!(redact_docker_host("not a url at all"), "custom");
}

#[test]
fn container_config_parses_user_hostname_and_environment() {
    let parsed = parse_container_config(
        br#"{"User":"agent","Hostname":"abc123def456","Env":["A=1","B=old","B=new","PATH=/usr/bin"],"WorkingDir":"/x"}"#,
    )
    .expect("valid config");
    assert_eq!(parsed.user, "agent");
    assert_eq!(parsed.hostname, "abc123def456");
    assert_eq!(parsed.environment.get("A").map(String::as_str), Some("1"));
    // Later duplicates win, as the engine applies them.
    assert_eq!(parsed.environment.get("B").map(String::as_str), Some("new"));
    assert_eq!(
        parsed.environment.get("PATH").map(String::as_str),
        Some("/usr/bin")
    );
    let empty =
        parse_container_config(br#"{"User":"","Hostname":null,"Env":null}"#).expect("empty config");
    assert_eq!(empty.user, "");
    assert_eq!(empty.hostname, "");
    assert!(empty.environment.is_empty());
    assert!(parse_container_config(br#"{"Env":["=novalue"]}"#).is_err());
    assert!(parse_container_config(br#"{"Env":["no-separator"]}"#).is_err());
    assert!(parse_container_config(br#"{"Env":{"A":"1"}}"#).is_err());
    assert!(parse_container_config(br#"{"User":["agent"]}"#).is_err());
    assert!(parse_container_config(br#"{"Hostname":["h"]}"#).is_err());
    assert!(parse_container_config(b"not json").is_err());
}

#[test]
fn image_identity_binds_the_created_container() {
    let id = format!("sha256:{}", "a".repeat(64));
    let record = |image: &str, config_image: &str| InspectedContainer {
        raw: Vec::new(),
        id: "b".repeat(64),
        name: "/aiperf-task-runlab1-t1".to_owned(),
        running: true,
        started_at: "2026-10-23T00:00:00Z".to_owned(),
        restart_count: 0,
        mounts: Vec::new(),
        image: image.to_owned(),
        config_image: config_image.to_owned(),
        task_label: None,
        #[cfg(unix)]
        run_label: None,
    };
    // A canonical image ID must equal the container's resolved `.Image`.
    assert!(verify_image_identity(&id, &record(&id, "ignored-tag")).is_ok());
    assert!(
        verify_image_identity(&id, &record(&format!("sha256:{}", "c".repeat(64)), &id)).is_err()
    );
    // Any other exact reference must round-trip through `.Config.Image`.
    assert!(verify_image_identity("aiperf-eval:t-1-2", &record(&id, "aiperf-eval:t-1-2")).is_ok());
    assert!(verify_image_identity("aiperf-eval:t-1-2", &record(&id, "aiperf-eval:other")).is_err());
}

#[test]
fn absent_container_diagnostics_are_exact() {
    let absent = |stdout: &[u8], stderr: &str| {
        reports_absent_container(stdout, format!("{stderr}\n").as_bytes(), "target")
    };
    assert!(absent(
        b"",
        "Error response from daemon: No such container: target"
    ));
    assert!(absent(
        b"",
        "Error response from daemon: No such object: target"
    ));
    assert!(absent(
        b"[]\n",
        "Error response from daemon: No such container: target"
    ));
    // Real Docker 29.8.1: `container inspect --format '{{json .}}' <absent>`
    // exits 1 with the template's bare document newline on stdout and the
    // exact daemon error on stderr (captured from the live daemon).
    assert!(absent(
        b"\n",
        "Error response from daemon: No such container: target"
    ));
    assert!(!absent(
        b"\n\n",
        "Error response from daemon: No such container: target"
    ));
    assert!(!absent(
        b"",
        "Error response from daemon: No such container: other"
    ));
    assert!(!absent(b"", "permission denied while trying to connect"));
    assert!(!absent(
        b"{}",
        "Error response from daemon: No such container: target"
    ));
    assert!(!absent(
        b"",
        "Error response from daemon: No such image: target"
    ));
}

#[test]
fn spec_validation_refuses_malformed_inputs() {
    let mut broken = spec("sha256:proof");
    assert!(admissible_spec(&broken));
    broken.image = "--privileged".to_owned();
    assert!(!admissible_spec(&broken));
    let mut broken = spec("img with space");
    assert!(!admissible_spec(&broken));
    broken = spec("sha256:proof");
    broken.workdir = "relative".to_owned();
    assert!(!admissible_spec(&broken));
    broken = spec("sha256:proof");
    broken.network_lease = String::new();
    assert!(!admissible_spec(&broken));
    assert!(aiperf_core::host_probe::cpu::CpuLimit::try_from(0_u64).is_err());
    broken = spec("sha256:proof");
    broken.memory_bytes = Some(0);
    assert!(!admissible_spec(&broken));
    broken = spec("sha256:proof");
    broken.user = Some("ro\0ot".to_owned());
    assert!(!admissible_spec(&broken));
}

#[cfg(unix)]
#[test]
fn admission_is_pure_and_defers_context_to_the_exact_container() {
    let Some(harness) = harness(crate::docker::frozen_clock::FrozenClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let mut spec = spec("sha256:proof");
    spec.workspace = Some((workspace.path().to_path_buf(), "/work".to_owned()));
    spec.environment = BTreeMap::from([
        ("B".to_owned(), "new".to_owned()),
        ("C".to_owned(), "3".to_owned()),
    ]);
    let admission = admit(&harness.mechanism, &spec, "t1");
    let prepared = admission.expect("admitted");
    assert_eq!(prepared.identity.task_id, "t1");
    assert_eq!(prepared.identity.backend, DOCKER_TASK_BACKEND);
    assert_eq!(prepared.identity.resource, "aiperf-task-runlab1-t1");
    assert_eq!(prepared.identity.container, "aiperf-task-runlab1-t1");
    assert_eq!(prepared.identity.image, "sha256:proof");
    assert!(prepared.identity.generation.is_empty());
    assert_eq!(prepared.identity.container_generation, None);
    assert_eq!(prepared.identity.site, harness.mechanism.site);
    assert_eq!(prepared.role, TaskRole::Agent);
    assert!(prepared.inputs.control_redactions.is_empty());
    assert!(prepared.inputs.agent_secret_environment.is_empty());
    // The shared factory retains selection; provider admission reads no defaults.
    assert!(prepared.inputs.user.is_none());
    // Admission staged nothing: the reserved authority source appears only at create.
    assert!(
        std::fs::symlink_metadata(
            std::fs::canonicalize(workspace.path())
                .unwrap()
                .join(AUTHORITY_SOURCE_DIRECTORY)
        )
        .is_err(),
        "admission must not stage the authority source"
    );
    assert!(
        !harness.fixture.join("calls").join("0").exists(),
        "admission performed no daemon work"
    );
    let again = admit(&harness.mechanism, &spec, "t2").expect("second admit");
    assert!(again.inputs.user.is_none());
    assert!(
        !harness.fixture.join("calls").join("0").exists(),
        "repeated admission performs no daemon work either"
    );
}

#[cfg(unix)]
#[test]
fn admission_refuses_bad_specs_without_effects() {
    let Some(harness) = harness(crate::docker::frozen_clock::FrozenClock::new()) else {
        return;
    };
    let workspace = tempfile::tempdir().expect("workspace");
    let mut base = spec("sha256:proof");
    base.workspace = Some((workspace.path().to_path_buf(), "/work".to_owned()));
    for (index, mutate) in [
        (|s: &mut ResolvedEnvironmentSpec| s.image = "--privileged".to_owned()) as fn(&mut _),
        |s| s.image = "img with space".to_owned(),
        |s| s.workdir = "relative".to_owned(),
        |s| s.network_lease = String::new(),
        |s| s.memory_bytes = Some(0),
    ]
    .into_iter()
    .enumerate()
    {
        let mut spec = base.clone();
        mutate(&mut spec);
        assert!(
            admit(&harness.mechanism, &spec, &format!("bad{index}")).is_err(),
            "case {index} refused"
        );
    }
    assert!(
        admit(&harness.mechanism, &base, "has space").is_err(),
        "task id is a Docker name token"
    );
    // A duplicate task id is never re-admitted.
    admit(&harness.mechanism, &base, "dup").expect("first admit");
    assert!(admit(&harness.mechanism, &base, "dup").is_err());
    // Reserved workspace targets and a pre-existing authority source refuse.
    for target in [
        "/aiperf-command-authority",
        "/work/.aiperf-command-authority-source/child",
    ] {
        let mut spec = base.clone();
        spec.workspace = Some((workspace.path().to_path_buf(), target.to_owned()));
        assert!(
            admit(&harness.mechanism, &spec, "reserved").is_err(),
            "{target}"
        );
    }
    let canonical = std::fs::canonicalize(workspace.path()).unwrap();
    std::fs::create_dir(canonical.join(AUTHORITY_SOURCE_DIRECTORY)).expect("collision fixture");
    assert!(admit(&harness.mechanism, &base, "collide").is_err());
    // Admission is pure: not even the successful admissions reached the
    // (fixture) daemon.
    assert!(
        !harness.fixture.join("calls").join("0").exists(),
        "admissions performed no CLI effects"
    );
}

#[cfg(unix)]
#[test]
fn path_protections_reflect_the_retained_workspace_mapping() {
    let Some(harness) = harness(crate::docker::frozen_clock::FrozenClock::new()) else {
        return;
    };
    // A workspace-less task reserves only the read-only authority subtree; its
    // environment-owned staging is never mounted, so no task path covers it.
    let open = admit(&harness.mechanism, &spec("sha256:proof"), "ws-none").expect("admit");
    let protections = harness
        .mechanism
        .path_protections(&open.identity)
        .expect("workspace-less inventory");
    assert_eq!(
        protections.protected_subtrees,
        [PathBuf::from(AUTHORITY_TARGET)]
    );
    assert!(protections.protected_leaves.is_empty());
    assert_eq!(
        protections.command_authority.as_deref(),
        Some(Path::new(AUTHORITY_EXECUTABLE))
    );
    assert!(protections.task_owned_mounts.is_empty());
    // A declared workspace adds its masked source alias as a second protected
    // subtree (a read-only/noexec tmpfs mount covering the alias), and the
    // workspace target as the one task-owned writable mount.
    let workspace = tempfile::tempdir().expect("workspace");
    let mut bound = spec("sha256:proof");
    bound.workspace = Some((workspace.path().to_path_buf(), "/work".to_owned()));
    let open = admit(&harness.mechanism, &bound, "ws-bound").expect("admit");
    let protections = harness
        .mechanism
        .path_protections(&open.identity)
        .expect("workspace inventory");
    assert_eq!(
        protections.protected_subtrees,
        [
            PathBuf::from(AUTHORITY_TARGET),
            Path::new("/work").join(AUTHORITY_SOURCE_DIRECTORY),
        ]
    );
    assert!(protections.protected_leaves.is_empty());
    assert_eq!(
        protections.command_authority.as_deref(),
        Some(Path::new(AUTHORITY_EXECUTABLE))
    );
    assert_eq!(protections.task_owned_mounts, [PathBuf::from("/work")]);
    // A foreign backend, an unknown task, or a mismatched resource is never
    // answered for — never a false-empty inventory.
    let mut foreign = open.identity.clone();
    foreign.backend = "kubernetes".to_owned();
    assert!(matches!(
        harness.mechanism.path_protections(&foreign),
        Err(TaskRuntimeError::Identity)
    ));
    let mut unknown = open.identity.clone();
    unknown.task_id = "never-admitted".to_owned();
    assert!(matches!(
        harness.mechanism.path_protections(&unknown),
        Err(TaskRuntimeError::Identity)
    ));
    let mut mismatched = open.identity.clone();
    mismatched.resource = "aiperf-task-runlab1-ws-none".to_owned();
    assert!(matches!(
        harness.mechanism.path_protections(&mismatched),
        Err(TaskRuntimeError::Identity)
    ));
}

#[cfg(unix)]
#[test]
fn docker_accelerator_admission_matches_harbor_capabilities() {
    let Some(harness) = harness(crate::docker::frozen_clock::FrozenClock::new()) else {
        return;
    };
    for (index, count) in [None, Some(0), Some(-1), Some(2)].into_iter().enumerate() {
        let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
        spec.accelerators.gpus = count;
        spec.accelerators.gpu_types = Some(vec!["not-a-GKE-type".into()]);
        assert!(admit(&harness.mechanism, &spec, &format!("gpu{index}")).is_ok());
    }
    let mut spec = spec(&format!("sha256:{}", "a".repeat(64)));
    spec.accelerators.tpu = Some(aiperf_core::model::agent::accelerator::TpuRequest {
        accelerator_type: "v6e".into(),
        topology: "2x2".into(),
    });
    assert!(matches!(
        admit(&harness.mechanism, &spec, "tpu"),
        Err(TaskRuntimeError::Unsupported)
    ));
    assert!(!harness.fixture.join("calls").join("0").exists());
}

/// The orphan backstop carries the caller's sweep policy rather than a
/// provider-wide constant: a suite coordinator resuming a run keeps its wider
/// listing bound, while an independent worker keeps one minute per pass.
#[test]
fn orphan_sweeper_carries_each_callers_bounds() {
    let clock: Rc<dyn Clock> = crate::docker::frozen_clock::FrozenClock::new();
    let source = DockerTaskMechanismSource::new();
    let coordinator = source
        .open_orphan_sweeper(&clock, OrphanSweepBounds::COORDINATOR)
        .expect("the Docker CLI sweeps its own label");
    assert_eq!(coordinator.bounds(), OrphanSweepBounds::COORDINATOR);
    let worker = source
        .open_orphan_sweeper(&clock, OrphanSweepBounds::WORKER)
        .expect("the Docker CLI sweeps its own label");
    assert_eq!(worker.bounds(), OrphanSweepBounds::WORKER);
    assert_ne!(coordinator.bounds(), worker.bounds());
}
