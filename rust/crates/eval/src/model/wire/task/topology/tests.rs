// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic topology value, parser and startup-plan producer fixtures.

use super::*;
use crate::model::wire::image::{ImagePlatform, REGISTRY_IMAGE_SCHEMA};
use crate::model::wire::plan::ComposeServiceName;
use std::collections::BTreeSet;

fn topology() -> HarborComposeTopology {
    HarborComposeTopology {
        project: ComposeProjectPlan {
            definition_path: "environment/docker-compose.yaml".into(),
            services: BTreeSet::from([
                ComposeServiceName::parse("main").unwrap(),
                ComposeServiceName::parse("sidecar").unwrap(),
            ]),
            build_timeout: Duration::from_secs(600),
            startup_timeout: Some(Duration::from_secs(120)),
        },
        compose_file: Some(b"services:\n  main:\n    build: .\n".to_vec()),
        extra_overlays: vec![ComposeOverlay {
            source: "compose-overlays/00000000.yaml".into(),
            bytes: b"services:\n  sidecar:\n    image: registry.example/s\n".to_vec(),
        }],
        main_source: ComposeMainSource::Build,
        storage_mb: Some(512),
        environment_archive_digest: ArtifactDigest::parse(format!("blake3:{}", "a".repeat(64)))
            .unwrap(),
        writable_mount_targets: vec!["/logs".into()],
        network: ComposeNetworkPolicy::Public,
    }
}

fn helper_mount() -> ComposeDocument {
    ComposeDocument {
        target: HELPER_COMPOSE_NAME.into(),
        bytes:
            b"{\"services\":{\"main\":{\"volumes\":[\"/__aiperf_helper:/__aiperf_helper:ro\"]}}}"
                .to_vec(),
    }
}

fn prepared_identity() -> RegistryImageIdentity {
    RegistryImageIdentity {
        schema: REGISTRY_IMAGE_SCHEMA.into(),
        repository: "registry.example/tasks/main".into(),
        manifest_digest: format!("sha256:{}", "b".repeat(64)),
        config_digest: format!("sha256:{}", "c".repeat(64)),
        platform: ImagePlatform {
            os: "linux".into(),
            architecture: "amd64".into(),
            variant: None,
        },
    }
}

#[test]
fn source_documents_preserve_own_order_and_prebuilt_adjacent_authoring() {
    let authored = b"services:\n  main:\n    build: ./custom\n    image: ${OWN_IMAGE}\n";
    let environment = BTreeMap::from([("OWN_IMAGE".into(), "own-image".into())]);
    for source in [
        ComposeMainSource::Build,
        ComposeMainSource::PrebuiltAuthored("base-image".into()),
    ] {
        let documents = render_compose_source_documents(
            &source,
            Some(authored),
            &[],
            &environment,
            Some(2.0),
            None,
        );
        assert_eq!(
            documents
                .iter()
                .map(|doc| doc.target.as_str())
                .collect::<Vec<_>>(),
            vec![
                RESOURCES_COMPOSE_NAME,
                if matches!(source, ComposeMainSource::Build) {
                    BUILD_COMPOSE_NAME
                } else {
                    PREBUILT_COMPOSE_NAME
                },
                "docker-compose.yaml",
                ENV_COMPOSE_NAME
            ]
        );
        assert_eq!(documents[2].bytes, authored);
        assert_eq!(documents[3].bytes, render_env_overlay(&environment));
        assert!(
            documents
                .iter()
                .all(|doc| doc.target != HELPER_COMPOSE_NAME)
        );
        assert!(
            documents
                .iter()
                .all(|doc| doc.target != PREPARED_COMPOSE_NAME)
        );
    }
}

#[test]
fn prepared_main_pin_is_final_without_mutating_authored_source_or_losing_observation_identity() {
    for policy in ["build", "never", "always", "every_0s"] {
        let mut topology = topology();
        let identity = prepared_identity();
        let expected_image = identity.image_reference();
        topology.main_source = ComposeMainSource::PrebuiltPrepared(identity.clone());
        topology.compose_file = Some(format!(
            "services:\n  main:\n    image: authored:must-not-resolve\n    build: ./must-not-build\n    pull_policy: {policy}\n"
        ).into_bytes());
        topology.extra_overlays.push(ComposeOverlay {
            source: "last-authored".into(),
            bytes: b"services:\n  main:\n    image: extra:must-not-resolve\n    build: ./also-must-not-build\n    pull_policy: build\n".to_vec(),
        });
        let original = topology.clone();
        let custody = topology.custody_digest();
        let documents = render_compose_source_documents(
            &topology.main_source,
            topology.compose_file.as_deref(),
            &topology.extra_overlays,
            &BTreeMap::new(),
            None,
            None,
        );
        let pin = documents.last().unwrap();
        assert_eq!(pin.target, PREPARED_COMPOSE_NAME);
        let pin: serde_yaml::Value = serde_yaml::from_slice(&pin.bytes).unwrap();
        let main = &pin["services"]["main"];
        assert_eq!(main["image"].as_str(), Some(expected_image.as_str()));
        assert_eq!(main["platform"].as_str(), Some("linux/amd64"));
        assert_eq!(
            main["pull_policy"].as_str(),
            Some("missing"),
            "fresh inner daemon may need the immutable digest pulled"
        );
        let serde_yaml::Value::Tagged(reset) = &main["build"] else {
            panic!("actual Compose reset tag must remove authored build, not merge null");
        };
        assert_eq!(reset.tag.to_string(), "!reset");
        assert!(reset.value.is_null());
        assert_eq!(
            documents[2].bytes,
            topology.compose_file.as_ref().unwrap().as_slice()
        );
        assert_eq!(topology, original);
        assert_eq!(topology.custody_digest(), custody);
        let plan = build_dind_startup_plan(
            &topology,
            "prepared-pin",
            &BTreeMap::new(),
            helper_mount(),
            "unused-build-name",
            None,
            None,
        )
        .unwrap();
        let TaskStartupStep::Run { argv, .. } = &plan.steps[steps_index(&plan, "up")] else {
            panic!("up step present");
        };
        let position = |suffix: &str| argv.iter().position(|arg| arg.ends_with(suffix)).unwrap();
        assert!(position(PREPARED_COMPOSE_NAME) > position(ENV_COMPOSE_NAME));
        assert!(position(PREPARED_COMPOSE_NAME) > position("docker-compose-extra-1.yaml"));
        assert!(position(PREPARED_COMPOSE_NAME) < position(HELPER_COMPOSE_NAME));
        assert!(plan.steps.iter().any(|step| matches!(step,
            TaskStartupStep::InstallFile { destination, .. } if destination.ends_with(PREPARED_COMPOSE_NAME)
        )));
        let observed = serde_json::json!({
            "Id": "a".repeat(64), "Image": identity.config_digest.clone(), "RestartCount": 0,
            "Config": {"Image": expected_image.clone(), "User": "0", "Env": [], "WorkingDir": "/"},
            "State": {"Running": true, "Status": "running", "StartedAt": "2026-10-20T00:00:00Z"},
            "Mounts": [],
        });
        let activation =
            parse_service_activation("main", &serde_json::to_vec(&observed).unwrap()).unwrap();
        assert_eq!(activation.image, identity.image_reference());
        assert_eq!(activation.image_id, identity.config_digest);
        let mut different_pin = topology.clone();
        let ComposeMainSource::PrebuiltPrepared(identity) = &mut different_pin.main_source else {
            panic!("unexpected test case")
        };
        identity.manifest_digest = format!("sha256:{}", "d".repeat(64));
        assert_ne!(different_pin.custody_digest(), custody);
    }
}

#[test]
fn prepared_platform_tuple_overrides_authoring_and_participates_in_custody() {
    let mut digests = BTreeSet::new();
    for (architecture, variant, expected) in [
        ("amd64", None, "linux/amd64"),
        ("arm64", None, "linux/arm64"),
        ("arm64", Some("v8"), "linux/arm64/v8"),
        ("arm64", Some("v9"), "linux/arm64/v9"),
        ("arm", Some("v7"), "linux/arm/v7"),
        ("ppc64le", None, "linux/ppc64le"),
    ] {
        let mut topology = topology();
        let mut identity = prepared_identity();
        identity.platform.architecture = architecture.into();
        identity.platform.variant = variant.map(str::to_owned);
        topology.main_source = ComposeMainSource::PrebuiltPrepared(identity);
        let authored =
            b"services:\n  main:\n    image: authored:tag\n    platform: linux/386\n    build: .\n";
        topology.compose_file = Some(authored.to_vec());
        let docs = render_compose_source_documents(
            &topology.main_source,
            Some(authored),
            &[],
            &BTreeMap::new(),
            None,
            None,
        );
        let pin: serde_yaml::Value = serde_yaml::from_slice(&docs.last().unwrap().bytes).unwrap();
        assert_eq!(pin["services"]["main"]["platform"].as_str(), Some(expected));
        assert_eq!(docs[2].bytes, authored);
        assert!(
            digests.insert(topology.custody_digest()),
            "full tuple must be source-bound: {expected}"
        );
        let mut wrong_config = topology.clone();
        let ComposeMainSource::PrebuiltPrepared(identity) = &mut wrong_config.main_source else {
            panic!("unexpected test case")
        };
        identity.config_digest = format!("sha256:{}", "e".repeat(64));
        assert_ne!(topology.custody_digest(), wrong_config.custody_digest());
    }
}

#[test]
fn validate_requires_main_service_and_some_authored_document() {
    let mut topology = self::topology();
    topology.validate().unwrap();
    topology
        .project
        .services
        .remove(&ComposeServiceName::parse("main").unwrap());
    assert!(topology.validate().is_err());
    let mut topology = self::topology();
    topology.compose_file = None;
    topology.extra_overlays.clear();
    assert!(topology.validate().is_err());
    // An explicitly empty authored document remains a valid authored position.
    let mut topology = self::topology();
    topology.compose_file = Some(Vec::new());
    topology.validate().unwrap();
    // Empty overlay bytes stay authored; empty provenance labels do not.
    let mut topology = self::topology();
    topology.extra_overlays[0].bytes.clear();
    topology.validate().unwrap();
    topology.extra_overlays[0].source.clear();
    assert!(topology.validate().is_err());
    // Storage keeps the authored integer; the platform API owns admission.
    for mb in [i64::MIN, -1, 0, 1, i64::MAX] {
        let mut topology = self::topology();
        topology.storage_mb = Some(mb);
        topology.validate().unwrap();
    }
}

#[test]
fn custody_digest_is_canonical_and_sensitive() {
    let baseline = topology().custody_digest();
    assert_eq!(topology().custody_digest(), baseline);
    let mut renamed = topology();
    renamed
        .project
        .services
        .insert(ComposeServiceName::parse("other").unwrap());
    assert_ne!(renamed.custody_digest(), baseline);
    let mut extra = topology();
    extra.compose_file = None;
    assert_ne!(extra.custody_digest(), baseline);
    let mut network = topology();
    network.network = ComposeNetworkPolicy::NoNetwork;
    assert_ne!(network.custody_digest(), baseline);
}

#[test]
fn custody_digest_preserves_signed_storage_and_presence() {
    let mut topology = topology();
    let mut digests = BTreeSet::new();
    for storage in [
        None,
        Some(0),
        Some(-1),
        Some(1),
        Some(i64::MIN),
        Some(i64::MAX),
    ] {
        topology.storage_mb = storage;
        topology.validate().unwrap();
        assert!(digests.insert(topology.custody_digest()), "{storage:?}");
        assert_eq!(topology.custody_digest(), topology.clone().custody_digest());
    }
}

#[test]
fn startup_plan_preserves_pinned_overlay_order_and_bounds() {
    let topology = topology();
    let plan = build_dind_startup_plan(
        &topology,
        "aiperf-agent-abc123",
        &BTreeMap::from([("TASK_VARIABLE".into(), "value".into())]),
        helper_mount(),
        "hb__aiperf-agent-abc123",
        Some(1.5),
        Some(2048),
    )
    .unwrap();
    let TaskStartupStep::Poll { argv, .. } = &plan.steps[0] else {
        panic!("daemon readiness probes first");
    };
    assert_eq!(argv, &["docker", "info"]);
    let installs: Vec<(&str, &[u8])> = plan
        .steps
        .iter()
        .filter_map(|step| match step {
            TaskStartupStep::InstallFile {
                destination, bytes, ..
            } => Some((destination.as_str(), bytes.as_slice())),
            _ => None,
        })
        .collect();
    let order: Vec<&str> = installs
        .iter()
        .map(|(destination, _)| *destination)
        .collect();
    assert_eq!(
        order,
        [
            "/harbor/compose/docker-compose-resources.json",
            "/harbor/compose/docker-compose-build.yaml",
            "/harbor/compose/docker-compose-extra-0.yaml",
            "/harbor/compose/docker-compose-environment.json",
            "/harbor/compose/docker-compose-helper.json",
        ]
    );
    assert_eq!(
        installs[1].1,
        BUILD_COMPOSE_TEMPLATE.as_bytes(),
        "pinned build template is verbatim"
    );
    assert_eq!(installs[2].1, topology.extra_overlays[0].bytes.as_slice());
    assert_eq!(installs[4].1, helper_mount().bytes.as_slice());
    // The build and up commands address the pinned project and overlay order.
    let TaskStartupStep::Run {
        argv: build,
        timeout,
        ..
    } = &plan.steps[steps_index(&plan, "build")]
    else {
        panic!("build step runs docker compose build");
    };
    assert_eq!(*timeout, Duration::from_secs(600));
    let TaskStartupStep::Run {
        argv: up,
        timeout,
        environment,
        ..
    } = &plan.steps[steps_index(&plan, "up")]
    else {
        panic!("up step runs docker compose up -d");
    };
    assert_eq!(*timeout, Duration::from_secs(120));
    assert!(matches!(
        plan.steps[steps_index(&plan, "up") - 1],
        TaskStartupStep::BeginReadiness { timeout: Some(cap) } if cap == Duration::from_secs(120)
    ));
    assert_eq!(environment["TASK_VARIABLE"], "value");
    assert_eq!(environment["MAIN_IMAGE_NAME"], "hb__aiperf-agent-abc123");
    assert_eq!(environment["CONTEXT_DIR"], DIND_ENVIRONMENT_DIRECTORY);
    assert_eq!(environment["CPUS"], "1.5");
    assert_eq!(environment["MEMORY"], "2048M");
    assert!(up.ends_with(&["up".to_string(), "-d".to_string(), "--wait".to_string()]));
    let _ = build;
    let flags = compose_flags(&plan);
    assert_eq!(
        flags,
        [
            "/harbor/compose/docker-compose-resources.json",
            "/harbor/compose/docker-compose-build.yaml",
            "/harbor/environment/docker-compose.yaml",
            "/harbor/compose/docker-compose-extra-0.yaml",
            "/harbor/compose/docker-compose-environment.json",
            "/harbor/compose/docker-compose-helper.json",
        ]
    );
    let TaskStartupStep::Poll { argv, timeout, .. } = &plan.steps[steps_index(&plan, "true")]
    else {
        panic!("main readiness probes exec acceptance");
    };
    assert_eq!(*timeout, topology.project.build_timeout());
    assert!(argv.ends_with(&["exec".into(), "-T".into(), "main".into(), "true".into()]));
    let TaskStartupStep::ObserveService {
        service,
        argv,
        output_path,
        ..
    } = plan.steps.last().unwrap()
    else {
        panic!("the final step observes the main service generation");
    };
    assert_eq!(service, "main");
    assert_eq!(output_path, OBSERVATION_OUTPUT_PATH);
    assert!(argv[2].contains("docker inspect --format"));
    assert!(argv[2].contains(OBSERVATION_OUTPUT_PATH));
}

#[test]
fn omitted_readiness_cap_tracks_whole_budget_and_marker_has_no_work_time() {
    for cap in [None, Some(Duration::from_secs(120))] {
        let mut topology = topology();
        topology.project.build_timeout = Duration::from_secs(1800);
        topology.project.startup_timeout = cap;
        let plan = build_dind_startup_plan(
            &topology,
            "budget",
            &BTreeMap::new(),
            helper_mount(),
            "main",
            None,
            None,
        )
        .unwrap();
        let up_index = steps_index(&plan, "up");
        assert!(
            matches!(plan.steps[up_index - 1], TaskStartupStep::BeginReadiness { timeout } if timeout == cap)
        );
        assert!(
            matches!(plan.steps[up_index], TaskStartupStep::Run { timeout, .. }
            if timeout == cap.unwrap_or(Duration::from_secs(1800)))
        );
        let mut without_marker = plan.clone();
        without_marker.steps.remove(up_index - 1);
        assert_eq!(
            plan.checked_timeout_sum(),
            without_marker.checked_timeout_sum()
        );
    }
    let mut absent = topology();
    absent.project.startup_timeout = None;
    let mut explicit = absent.clone();
    explicit.project.startup_timeout = Some(explicit.project.build_timeout);
    assert_ne!(absent.custody_digest(), explicit.custody_digest());
}

fn steps_index(plan: &TaskStartupPlan, marker: &str) -> usize {
    plan.steps
        .iter()
        .position(|step| match step {
            TaskStartupStep::Run { argv, .. } | TaskStartupStep::Poll { argv, .. } => {
                argv.iter().any(|argument| argument == marker)
            }
            _ => false,
        })
        .unwrap()
}
fn compose_flags(plan: &TaskStartupPlan) -> Vec<String> {
    plan.steps
        .iter()
        .find_map(|step| match step {
            TaskStartupStep::Run { argv, .. } if argv.iter().any(|a| a == "build") => {
                let mut flags = Vec::new();
                let mut iter = argv.iter();
                while let Some(argument) = iter.next() {
                    if argument == "-f" {
                        flags.push(iter.next().unwrap().clone());
                    }
                }
                Some(flags)
            }
            _ => None,
        })
        .unwrap()
}

#[test]
fn startup_plan_omits_task_document_and_network_overlay_when_unauthored() {
    let mut topology = self::topology();
    topology.compose_file = None;
    topology.network = ComposeNetworkPolicy::NoNetwork;
    let plan = build_dind_startup_plan(
        &topology,
        "aiperf-agent-abc123",
        &BTreeMap::new(),
        helper_mount(),
        "hb__aiperf-agent-abc123",
        None,
        None,
    )
    .unwrap();
    let flags = compose_flags(&plan);
    assert!(!flags.iter().any(|flag| flag.contains("/environment/")));
    assert!(flags.iter().any(|flag| flag.contains("no-network")));
    assert_eq!(
        flags.last().map(String::as_str),
        Some("/harbor/compose/docker-compose-helper.json")
    );
    // Without authored resources the reservations overlay is an empty main.
    let TaskStartupStep::InstallFile { bytes, .. } = &plan.steps[1] else {
        panic!("resources overlay installs second");
    };
    let document: serde_json::Value = serde_json::from_slice(bytes).unwrap();
    assert_eq!(document["services"]["main"], serde_json::json!({}));
}

#[test]
fn startup_plan_applies_the_pinned_no_network_overlay_last_over_authored() {
    let mut topology = self::topology();
    topology.network = ComposeNetworkPolicy::NoNetwork;
    let plan = build_dind_startup_plan(
        &topology,
        "aiperf-agent-abc123",
        &BTreeMap::new(),
        helper_mount(),
        "hb__aiperf-agent-abc123",
        None,
        None,
    )
    .unwrap();
    // Pinned Harbor `_compose_file_flags`: the no-network overlay is
    // appended last over the resources/build/authored/extra/environment
    // documents so it forces `main` off the network; only the native helper
    // mount overlay (volume mounts only, no network keys) follows it.
    let flags = compose_flags(&plan);
    assert_eq!(
        flags,
        [
            "/harbor/compose/docker-compose-resources.json",
            "/harbor/compose/docker-compose-build.yaml",
            "/harbor/environment/docker-compose.yaml",
            "/harbor/compose/docker-compose-extra-0.yaml",
            "/harbor/compose/docker-compose-environment.json",
            "/harbor/compose/docker-compose-no-network.yaml",
            "/harbor/compose/docker-compose-helper.json",
        ]
    );
    // The staged overlay is the pinned template byte-for-byte and parses to
    // the actual network cut on the main service.
    let installs: Vec<(&str, &[u8])> = plan
        .steps
        .iter()
        .filter_map(|step| match step {
            TaskStartupStep::InstallFile {
                destination, bytes, ..
            } => Some((destination.as_str(), bytes.as_slice())),
            _ => None,
        })
        .collect();
    let (destination, bytes) = installs
        .iter()
        .find(|(destination, _)| *destination == "/harbor/compose/docker-compose-no-network.yaml")
        .expect("the no-network overlay is staged");
    assert_eq!(
        *destination,
        "/harbor/compose/docker-compose-no-network.yaml"
    );
    assert_eq!(*bytes, NO_NETWORK_COMPOSE_TEMPLATE.as_bytes());
    // The pinned overlay is YAML (the generated resources/environment
    // overrides are the JSON documents); parse it with the owning serde_yaml.
    let document: serde_yaml::Value = serde_yaml::from_slice(bytes).unwrap();
    assert_eq!(
        document["services"]["main"]["network_mode"].as_str(),
        Some("none")
    );
    // Every compose invocation in the plan carries the same overlay order.
    for step in &plan.steps {
        let argv = match step {
            TaskStartupStep::Run { argv, .. } | TaskStartupStep::Poll { argv, .. } => argv,
            _ => continue,
        };
        if argv.iter().any(|argument| argument == "-f") {
            let mut files = Vec::new();
            let mut iter = argv.iter();
            while let Some(argument) = iter.next() {
                if argument == "-f" {
                    files.push(iter.next().unwrap().clone());
                }
            }
            assert_eq!(files, flags, "compose argv must reuse the pinned order");
        }
    }
}

#[test]
fn network_posture_names_its_provider_neutral_lease() {
    assert_eq!(ComposeNetworkPolicy::Public.network_lease(), "unrestricted");
    assert_eq!(ComposeNetworkPolicy::NoNetwork.network_lease(), "none");
}

#[test]
fn startup_plan_binds_prebuilt_image_reference_verbatim_or_pinned() {
    let mut topology = self::topology();
    topology.main_source = ComposeMainSource::PrebuiltAuthored("registry.example/main:tag".into());
    let plan = build_dind_startup_plan(
        &topology,
        "aiperf-agent-abc123",
        &BTreeMap::new(),
        helper_mount(),
        "hb__aiperf-agent-abc123",
        None,
        None,
    )
    .unwrap();
    let TaskStartupStep::Run { environment, .. } = &plan.steps[steps_index(&plan, "up")] else {
        panic!("up step present");
    };
    assert_eq!(
        environment["PREBUILT_IMAGE_NAME"],
        "registry.example/main:tag"
    );
    let installs: Vec<&str> = plan
        .steps
        .iter()
        .filter_map(|step| match step {
            TaskStartupStep::InstallFile { destination, .. } => Some(destination.as_str()),
            _ => None,
        })
        .collect();
    assert!(installs.contains(&"/harbor/compose/docker-compose-prebuilt.yaml"));
    let mut topology = self::topology();
    topology.main_source = ComposeMainSource::PrebuiltPrepared(prepared_identity());
    let plan = build_dind_startup_plan(
        &topology,
        "aiperf-agent-abc123",
        &BTreeMap::new(),
        helper_mount(),
        "hb__aiperf-agent-abc123",
        None,
        None,
    )
    .unwrap();
    let TaskStartupStep::Run { environment, .. } = &plan.steps[steps_index(&plan, "up")] else {
        panic!("up step present");
    };
    assert_eq!(
        environment["PREBUILT_IMAGE_NAME"],
        prepared_identity().image_reference()
    );
}

#[test]
fn service_activation_parses_exact_daemon_evidence() {
    let inspect = serde_json::json!({
        "Id": "a".repeat(64),
        "Image": format!("sha256:{}", "b".repeat(64)),
        "RestartCount": 0,
        "Config": {
            "Image": "registry.example/main:tag",
            "User": "1000",
            "Env": ["PATH=/usr/bin", "EMPTY="],
            "WorkingDir": "/app"
        },
        "State": {"Running": true, "Status": "running", "StartedAt": "2026-10-19T00:00:00Z"},
        "Mounts": [
            {"Type": "bind", "Source": "/__aiperf_helper", "Destination": "/__aiperf_helper", "RW": false},
            {"Type": "bind", "Source": "/", "Destination": "/host", "RW": true},
            {"Type": "volume", "Source": "/var/lib/docker/volumes/v/_data", "Destination": "/data", "RW": true}
        ]
    });
    let activation =
        parse_service_activation("main", serde_json::to_string(&inspect).unwrap().as_bytes())
            .unwrap();
    assert_eq!(activation.container_id, "a".repeat(64));
    assert_eq!(activation.image, "registry.example/main:tag");
    assert_eq!(activation.image_id, format!("sha256:{}", "b".repeat(64)));
    assert_eq!(activation.user, "1000");
    assert_eq!(activation.environment, ["PATH=/usr/bin", "EMPTY="]);
    assert_eq!(activation.working_directory, "/app");
    assert_eq!(activation.started_at, "2026-10-19T00:00:00Z");
    assert_eq!(activation.restart_count, 0);
    // Only bind entries are retained, in daemon order; the volume entry has no
    // authored outer origin and none is guessed.
    assert_eq!(
        activation.mounts,
        [
            ServiceMount {
                source: "/__aiperf_helper".into(),
                destination: "/__aiperf_helper".into(),
                is_writable: false,
            },
            ServiceMount {
                source: "/".into(),
                destination: "/host".into(),
                is_writable: true,
            },
        ]
    );
    // Not-running and malformed evidence refuse.
    let mut stopped = inspect.clone();
    stopped["State"]["Running"] = serde_json::json!(false);
    assert!(
        parse_service_activation("main", serde_json::to_string(&stopped).unwrap().as_bytes())
            .is_err()
    );
    let mut bad_env = inspect.clone();
    bad_env["Config"]["Env"] = serde_json::json!(["PATH=/usr/bin", 7]);
    assert!(
        parse_service_activation("main", serde_json::to_string(&bad_env).unwrap().as_bytes())
            .is_err()
    );
    let mut short_id = inspect.clone();
    short_id["Id"] = serde_json::json!("abc");
    assert!(
        parse_service_activation("main", serde_json::to_string(&short_id).unwrap().as_bytes())
            .is_err()
    );
    let mut missing_restart = inspect.clone();
    missing_restart
        .as_object_mut()
        .unwrap()
        .remove("RestartCount");
    assert!(
        parse_service_activation(
            "main",
            serde_json::to_string(&missing_restart).unwrap().as_bytes()
        )
        .is_err()
    );
    // Mount evidence is never fabricated: a missing key or a malformed entry
    // refuses rather than reporting a silently empty observation.
    let mut missing_mounts = inspect.clone();
    missing_mounts.as_object_mut().unwrap().remove("Mounts");
    assert!(
        parse_service_activation(
            "main",
            serde_json::to_string(&missing_mounts).unwrap().as_bytes()
        )
        .is_err()
    );
    for replacement in [
        serde_json::json!([{"Type": "bind", "Destination": "/x", "RW": true}]),
        serde_json::json!([{"Type": "bind", "Source": "/a", "Destination": "/x", "RW": "yes"}]),
        serde_json::json!([{"Type": "bind", "Source": "relative", "Destination": "/x", "RW": true}]),
        serde_json::json!([{"Type": "bind", "Source": "/a", "Destination": "/x/../y", "RW": true}]),
    ] {
        let mut malformed = inspect.clone();
        malformed["Mounts"] = replacement;
        assert!(
            parse_service_activation(
                "main",
                serde_json::to_string(&malformed).unwrap().as_bytes()
            )
            .is_err()
        );
    }
}
