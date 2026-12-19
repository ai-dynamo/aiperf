// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Complete immutable bundle to existing suite/task-image composition, without network effects.

use super::*;
#[path = "../../../tests/kube_deployment/support/controller_fixture.rs"]
mod controller_fixture;
use aiperf_eval::model::wire::import::HarborDatasetLockV1;
use aiperf_eval::source::import::{HarborSource, SourceAcquirer};
use aiperf_eval::source::inputs::{CaptureRequest, CaptureSources, capture};
use controller_fixture::{fixture, fixture_with_compose, fixture_with_edit, fixture_with_members};
use serde_json::json;
use sha2::{Digest, Sha256};

use controller_fixture::scratch;

fn fresh_custody(prepared: &PreparedControllerEvalRun) -> std::sync::Arc<KubernetesRunCustody> {
    std::sync::Arc::new(
        KubernetesRunCustody::for_fresh_run(
            kube::Config::new("https://127.0.0.1:1".parse().unwrap()),
            prepared.bootstrap.slot.workload_namespace.name.clone(),
            prepared.bootstrap.slot.workload_namespace.uid.clone(),
        )
        .unwrap(),
    )
}

fn v1_lock(inputs: &AcquiredInputs) -> &HarborDatasetLockV1 {
    let ExecutableDatasetLock::V1(lock) = inputs.lock() else {
        panic!("V1 fixture")
    };
    lock
}

#[test]
fn detached_pull_secret_selection_requires_slot_authority() {
    for admitted in [false, true] {
        let (mut bootstrap, inputs) = fixture_with_edit(
            "http://model.eval.svc:8000/v1",
            &[],
            &[],
            false,
            |config, _| {
                config["sandbox"]["kubernetes"]["image_pull_secrets"] = json!(["nvcr-pull"]);
            },
        );
        if admitted {
            bootstrap.slot.task_image_pull_secrets = vec!["nvcr-pull".into()];
            bootstrap.spec.runtime.slot.sha256 = bootstrap.slot.digest().unwrap();
            bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
        }
        let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new());
        if admitted {
            let prepared = prepared.unwrap();
            prepared.task_source(fresh_custody(&prepared)).unwrap();
        } else {
            assert!(matches!(prepared, Err(EngineError::Binding)));
        }
    }
}

fn select_dind_fixture(config: &mut serde_json::Value, images: &mut serde_json::Value) {
    let mut daemon = images["entries"][0].clone();
    daemon["task"] = json!("dind-daemon");
    daemon["image"]["repository"] = json!("registry.example/fixture/dind");
    config["sandbox"]["kubernetes"]["dind_image"] = daemon["image"].clone();
    images["entries"].as_array_mut().unwrap().push(daemon);
}

#[test]
fn detached_task_and_mcp_references_never_borrow_controller_model_or_service_environment() {
    const NAMES: [&str; 3] = [
        "AIPERF_DETACHED_CONTROLLER_CANARY",
        "AIPERF_DETACHED_MODEL_CANARY",
        "AIPERF_DETACHED_SERVICE_CANARY",
    ];
    // The isolated child inherits its whole environment: point its scratch at
    // tmpfs so the eighteen capture/prepare cycles do not fsync a shared disk.
    let child_scratch = scratch::tempdir();
    if crate::kube::deployment::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::detached_task_and_mcp_references_never_borrow_controller_model_or_service_environment"
        ),
        &[
            (NAMES[0], Some("controller-only")),
            (NAMES[1], Some("model-only")),
            (NAMES[2], Some("service-only")),
            ("TMPDIR", child_scratch.path().to_str()),
        ],
    ) {
        return;
    }
    for name in NAMES {
        assert!(
            std::env::var(name).is_ok(),
            "explicit child-process canary exists"
        );
        for is_mcp in [false, true] {
            let fixture = |template: &str| {
                let extra = if is_mcp {
                    format!(
                        "[environment]\nmcp_servers = [{{ name = \"private\", transport = \"http\", url = \"https://mcp.invalid/http\", headers = {{ X-Task-Value = \"Value {template}\" }} }}]\n"
                    )
                } else {
                    String::new()
                };
                fixture_with_members(
                    "http://model.eval.svc:8000/v1",
                    &[],
                    &[],
                    false,
                    &[("alpha", "alpha"), ("beta", "beta")],
                    &extra,
                    |config, _| {
                        config["endpoint_profiles"]["model"]["api_key_env"] = json!(NAMES[1]);
                        if is_mcp {
                            config["endpoint_profiles"]["model"]["type"] = json!("messages");
                            config["agent"] = json!({"kind":"external", "provider":"claude-code", "limits":{"wall_time_seconds":600.0}});
                        } else {
                            config["agent"]["env"] = json!({"TASK_REF":template});
                        }
                    },
                )
            };
            let template = format!("${{{name}}}");
            let (bootstrap, inputs) = fixture(&template);
            assert!(
                matches!(
                    PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
                    Err(EngineError::Preparation)
                ),
                "unadmitted reference must fail before any pod provisioning"
            );
            let (bootstrap, inputs) = fixture(&template);
            let prepared = PreparedControllerEvalRun::prepare(
                bootstrap,
                inputs,
                BTreeMap::from([(
                    name.into(),
                    aiperf_workloads::agent::api::environment::SecretValue::new(
                        "admitted-task-value",
                    ),
                )]),
            )
            .unwrap();
            let value = if is_mcp {
                prepared.tasks[0].inputs.provider_secret_environment()["AIPERF_MCP_AUTH_0_0"]
                    .exposed()
            } else {
                prepared.tasks[0].agent_environment_values()["TASK_REF"].exposed()
            };
            assert_eq!(
                value,
                if is_mcp {
                    "Value admitted-task-value"
                } else {
                    "admitted-task-value"
                }
            );
            let fallback = format!("${{{name}:-authored-default}}");
            let (bootstrap, inputs) = fixture(&fallback);
            let prepared =
                PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
            let value = if is_mcp {
                prepared.tasks[0].inputs.provider_secret_environment()["AIPERF_MCP_AUTH_0_0"]
                    .exposed()
            } else {
                prepared.tasks[0].agent_environment_values()["TASK_REF"].exposed()
            };
            assert_eq!(
                value,
                if is_mcp {
                    "Value authored-default"
                } else {
                    "authored-default"
                }
            );
        }
    }
}

#[test]
fn exact_partial_duplicate_selection_survives_publication_and_controller_preparation() {
    for selected in [0, 1, 2] {
        let (bootstrap, inputs) = fixture_with_members(
            "http://model.eval.svc:8000/v1",
            &[],
            &[],
            false,
            &[("shared", "alpha"), ("shared", "beta"), ("shared", "alpha")],
            "",
            |config, _| {
                config["dataset"]["tasks"] = json!(["shared"]);
                config["dataset"]["selected_ordinals"] = json!([selected]);
            },
        );
        let selected_digest = v1_lock(&inputs)
            .select_ordinals(&["shared".into()], &[selected], None)
            .unwrap()
            .digest_sha256()
            .to_owned();
        let prepared =
            PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
        assert_eq!(prepared.tasks.len(), 1);
        assert_eq!(prepared.tasks[0].manifest.name, "shared");
        assert_eq!(prepared.tasks[0].manifest.ordinal, selected);
        assert_eq!(prepared.tasks[0].manifest.selection_sha256, selected_digest);
        assert_eq!(
            prepared.images.len(),
            1,
            "a name match must not admit an unselected source's other image"
        );
    }
}

#[test]
fn selected_dind_is_verified_independently_of_selected_task_names() {
    let (bootstrap, inputs) = fixture_with_edit(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        select_dind_fixture,
    );
    let identity = bootstrap.spec.runtime.dind_image.clone().unwrap();
    let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
    assert_eq!(prepared.tasks.len(), 1);
    assert_eq!(prepared.tasks[0].manifest.name, "alpha");
    assert_eq!(prepared.images.len(), 1);
    assert!(prepared.dind.is_some());
    assert_eq!(
        prepared
            .config
            .sandbox
            .as_ref()
            .unwrap()
            .kubernetes
            .as_ref()
            .unwrap()
            .dind_image
            .as_ref(),
        Some(&identity)
    );
    prepared.task_source(fresh_custody(&prepared)).unwrap();
}

#[test]
fn dind_configuration_missing_metadata_and_tampered_metadata_are_rejected() {
    for mismatch in ["missing", "different", "corrupt"] {
        let (bootstrap, inputs) = fixture_with_edit(
            "http://model.eval.svc:8000/v1",
            &[],
            &[],
            false,
            |config, images| {
                select_dind_fixture(config, images);
                match mismatch {
                    "missing" => {
                        images["entries"].as_array_mut().unwrap().pop();
                    }
                    "different" => {
                        config["sandbox"]["kubernetes"]["dind_image"]["repository"] =
                            json!("registry.example/fixture/not-present")
                    }
                    "corrupt" => {
                        images["entries"][2]["config_json"] = json!(
                            "{\"os\":\"linux\",\"architecture\":\"amd64\",\"config\":{\"User\":\"tampered\"}}"
                        )
                    }
                    _ => panic!("unexpected test case"),
                }
            },
        );
        assert!(
            PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).is_err(),
            "{mismatch}"
        );
    }
    let (mut bootstrap, inputs) = fixture_with_edit(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        select_dind_fixture,
    );
    bootstrap.spec.runtime.dind_image = None;
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    assert!(matches!(
        PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
        Err(EngineError::Binding)
    ));
    let (mut bootstrap, inputs) = fixture();
    bootstrap.spec.runtime.dind_image = Some(bootstrap.spec.runtime.helper.image.clone());
    bootstrap.slot.dind_image = bootstrap.spec.runtime.dind_image.clone();
    bootstrap.spec.runtime.slot.sha256 = bootstrap.slot.digest().unwrap();
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    assert!(matches!(
        PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
        Err(EngineError::Binding)
    ));
}

#[test]
fn mismatched_locked_configuration_is_rejected_before_preparation() {
    let (mut bootstrap, inputs) = fixture();
    bootstrap.spec.execution.policy_sha256 = "0".repeat(64);
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    assert!(matches!(
        PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
        Err(EngineError::Binding)
    ));
}

#[test]
fn admitted_task_values_resolve_privately_without_entering_retained_config() {
    use aiperf_workloads::agent::api::environment::SecretValue;

    let (bootstrap, inputs) = fixture_with_edit(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        |config, _| config["agent"]["env"] = json!({"TASK_MODE": "${ADMITTED:-fallback}"}),
    );
    let prepared = PreparedControllerEvalRun::prepare(
        bootstrap,
        inputs,
        BTreeMap::from([("ADMITTED".into(), SecretValue::new("private-task-canary"))]),
    )
    .unwrap();
    assert_eq!(
        prepared.tasks[0].agent_environment_values()["TASK_MODE"].exposed(),
        "private-task-canary"
    );
    assert!(
        !serde_yaml::to_string(&prepared.config)
            .unwrap()
            .contains("private-task-canary")
    );
}

#[test]
fn fractional_controller_capacity_blocks_a_second_full_core_reservation() {
    use aiperf_eval::runs::scheduler::capacity::{ResourceCapacityLedger, TrialResources};

    let (mut bootstrap, inputs) = fixture_with_edit(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        |config, _| {
            config["run"]["concurrency"] = json!({"trials": 2});
        },
    );
    bootstrap.spec.execution.task_capacity.cpu_millis = 1500;
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
    let host = prepared.host_capacity();
    let pools =
        aiperf_eval::runs::scheduler::resolve_pools(&prepared.config.run_or_default(), host);
    assert_eq!(pools.trials, 2);
    let limits = host.resource_limits(pools.trials).unwrap();
    assert_eq!(limits.cpu_millis(), 1500);
    let mut ledger = ResourceCapacityLedger::from(&limits);
    let full_core = TrialResources {
        cpu_millis: 1000,
        memory_bytes: 1,
    };
    assert!(ledger.try_reserve(&full_core));
    assert!(
        !ledger.try_reserve(&full_core),
        "a free trial slot cannot round the remaining 500m up to a core"
    );
    assert!(ledger.try_reserve(&TrialResources {
        cpu_millis: 500,
        memory_bytes: 1,
    }));
    ledger.release(&full_core);
    assert!(ledger.try_reserve(&full_core));
}

#[test]
fn admitted_task_pod_capacity_bounds_authored_trial_concurrency() {
    use aiperf_eval::runs::scheduler::capacity::{ResourceCapacityLedger, TrialResources};

    let (mut bootstrap, inputs) = fixture_with_edit(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        |config, _| {
            config["run"]["concurrency"] = json!({"trials": 2});
        },
    );
    bootstrap.spec.execution.task_capacity.pods = 1;
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
    let host = prepared.host_capacity();
    let pools =
        aiperf_eval::runs::scheduler::resolve_pools(&prepared.config.run_or_default(), host);
    assert_eq!(pools.trials, 1);

    let limits = host.resource_limits(2).unwrap();
    let mut ledger = ResourceCapacityLedger::from(&limits);
    let pod = TrialResources {
        cpu_millis: 1,
        memory_bytes: 1,
    };
    assert!(ledger.try_reserve(&pod));
    assert!(
        !ledger.try_reserve(&pod),
        "a second authored trial must wait for the admitted task Pod"
    );
    ledger.release(&pod);
    assert!(ledger.try_reserve(&pod));
}

#[test]
fn immutable_bundle_retains_and_admits_the_selected_private_verifier_image() {
    let (bootstrap, inputs) = fixture_with_members(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        &[("alpha", "alpha"), ("beta", "beta")],
        "[verifier.environment]\ndocker_image = 'checker:original-authored-reference'\n",
        |_, _| {},
    );
    let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
    assert_eq!(prepared.tasks.len(), 1);
    assert_eq!(prepared.images.len(), 2);
    let task = &prepared.tasks[0];
    assert_eq!(
        task.verifier_readiness()
            .unwrap()
            .image_source()
            .reference(),
        Some("checker:original-authored-reference")
    );
    let checker = task
        .verifier
        .as_ref()
        .unwrap()
        .registry_image
        .as_ref()
        .unwrap();
    assert!(
        prepared
            .images
            .iter()
            .any(|image| image.identity() == &checker.identity)
    );
    assert_eq!(v1_lock(&prepared.inputs).members().len(), 2);
}

#[test]
fn detached_preparation_rejects_missing_private_verifier_metadata_without_root_fallback() {
    let (bootstrap, inputs) = fixture_with_members(
        "http://model.eval.svc:8000/v1",
        &[],
        &[],
        false,
        &[("alpha", "alpha"), ("beta", "beta")],
        "[verifier.environment]\ndocker_image = 'checker:source'\n",
        |_, images| {
            images["entries"][0]
                .as_object_mut()
                .unwrap()
                .remove("verifier");
        },
    );
    assert!(matches!(
        PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
        Err(EngineError::Preparation)
    ));
}

#[test]
fn detached_root_verifier_requires_its_complete_original_source_record() {
    for missing in [false, true] {
        let (bootstrap, inputs) = fixture_with_members(
            "http://model.eval.svc:8000/v1",
            &[],
            &[],
            false,
            &[("alpha", "alpha"), ("beta", "beta")],
            "[verifier]\nenvironment_mode = 'separate'\n",
            |_, images| {
                if missing {
                    images["entries"][0]
                        .as_object_mut()
                        .unwrap()
                        .remove("verifier");
                }
            },
        );
        let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new());
        if missing {
            assert!(matches!(prepared, Err(EngineError::Preparation)));
        } else {
            let prepared = prepared.unwrap();
            let verifier = prepared.tasks[0].verifier.as_ref().unwrap();
            assert!(verifier.definition.is_none());
            assert!(verifier.registry_image.is_some());
            assert_eq!(verifier.workdir.as_deref(), Some("/testbed"));
            assert_eq!(prepared.images.len(), 2);
        }
    }
}

#[test]
fn immutable_bundle_binds_selected_images_and_retains_the_complete_lock() {
    let (bootstrap, inputs) = fixture();
    let prepared =
        PreparedControllerEvalRun::prepare(bootstrap.clone(), inputs, BTreeMap::new()).unwrap();
    assert_eq!(prepared.tasks.len(), 1);
    assert_eq!(prepared.tasks[0].manifest.name, "alpha");
    assert_eq!(prepared.images.len(), 1);
    assert!(prepared.dind.is_none());
    prepared.task_source(fresh_custody(&prepared)).unwrap();
    let root = tempfile::tempdir().unwrap();
    let directory = root.path().join("inputs");
    prepared.persist_inputs(&directory).unwrap();
    assert_eq!(
        std::fs::read(directory.join("authored-config.yaml")).unwrap(),
        prepared.inputs.config_bytes().unwrap()
    );
    assert!(prepared.persist_inputs(&directory).is_err());
    let receipt =
        serde_json::from_slice(&std::fs::read(directory.join("archive-receipt.json")).unwrap())
            .unwrap();
    let retained = aiperf_eval::source::inputs::read_archive(
        aiperf_eval::source::inputs::InputFormat::V1,
        std::fs::File::open(directory.join("sources.tar.gz")).unwrap(),
        &bootstrap.spec.input,
        &receipt,
    )
    .unwrap();
    assert_eq!(retained.lock(), prepared.inputs.lock());
    assert_eq!(
        retained
            .reacquire(HarborDatasetSourceLimits {
                bytes: 1024 * 1024,
                entries: 1000
            })
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn archive_replay_configures_ordered_compose_overlays_without_authored_paths() {
    let author = tempfile::tempdir().unwrap();
    let overlay = author.path().join("author.yaml");
    let exact = b"# authored CRLF\r\nservices:\r\n  sidecar: {image: alpine}\r\n";
    std::fs::write(&overlay, exact).unwrap();
    let overlays = aiperf_eval::source::inputs::capture_compose_overlays(
        &[overlay.clone(), overlay.clone()],
        HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 1000,
        },
    )
    .unwrap();
    let paths = [overlay.to_str().unwrap(), overlay.to_str().unwrap()];
    let (mut bootstrap, inputs) =
        fixture_with_compose("http://model.eval.svc:8000/v1", &paths, &overlays, true);
    drop(author);
    let mut bytes = Vec::new();
    let receipt = aiperf_eval::source::inputs::write_archive(&inputs, &mut bytes).unwrap();
    bootstrap.spec.input.max_compressed_bytes = receipt.compressed_bytes;
    bootstrap.spec.input.max_expanded_bytes = receipt.expanded_bytes;
    bootstrap.spec.input.max_entries = receipt.entries;
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    let decoded = aiperf_eval::source::inputs::read_archive(
        aiperf_eval::source::inputs::InputFormat::V1,
        bytes.as_slice(),
        &bootstrap.spec.input,
        &receipt,
    )
    .unwrap();
    let imported = decoded
        .reacquire(HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 1000,
        })
        .unwrap();
    let expected_environment = imported[&0].package.environment_archive().unwrap();
    let prepared = PreparedControllerEvalRun::prepare(bootstrap, decoded, BTreeMap::new()).unwrap();
    assert_eq!(prepared.tasks.len(), 1);
    assert_eq!(v1_lock(&prepared.inputs).members().len(), 2);
    assert!(prepared.config.sandbox.as_ref().unwrap().force_build);
    let topology = prepared.tasks[0].topology().unwrap();
    assert_eq!(topology.topology.extra_overlays, overlays);
    assert_eq!(
        topology.topology.main_source,
        aiperf_eval::model::wire::task::topology::ComposeMainSource::Build,
    );
    assert!(topology.topology.compose_file.is_none());
    assert_eq!(
        topology.environment_archive.as_ref(),
        expected_environment.as_slice()
    );
}

#[test]
fn detached_replay_rejects_missing_configured_overlay_before_selection() {
    let (bootstrap, inputs) = fixture_with_compose(
        "http://model.eval.svc:8000/v1",
        &["/must-not-read/overlay.yaml"],
        &[],
        true,
    );
    assert!(matches!(
        PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
        Err(EngineError::Binding)
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn explicit_services_are_required_before_protected_input_effects() {
    let (bootstrap, inputs) = fixture();
    let prepared = PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()).unwrap();
    let services = prepared.services(fresh_custody(&prepared)).unwrap();
    let root = tempfile::tempdir().unwrap();
    assert!(matches!(
        prepared.run(&root.path().join("run"), services).await,
        Err(EngineError::Binding)
    ));
    assert!(!root.path().join("inputs").exists());
    assert!(!root.path().join("run").exists());
}

fn selected_fixture(edit: impl FnOnce(&mut EvalRunConfig)) -> (EvalBootstrap, AcquiredInputs) {
    use aiperf_eval::model::wire::dataset::{
        AcquiredDatasetMember, DatasetFile, DatasetLockV2, DatasetMetric, DatasetProvenance,
        DatasetRelease, DatasetReleaseMember, DatasetTaskSource,
    };
    use aiperf_eval::source::import::HarborImporter;
    let (mut bootstrap, original) = fixture();
    let mut sources = BTreeMap::new();
    for (ordinal, member) in [1, 7]
        .into_iter()
        .zip(v1_lock(&original).metadata().members())
    {
        let origin = HarborSource::pinned_git(
            member.git_url(),
            member.git_commit_id(),
            format!("{}/task.toml", member.path()),
        )
        .unwrap();
        sources.insert(
            ordinal,
            original
                .source_acquirer()
                .acquire_artifact(&origin)
                .unwrap(),
        );
    }
    let package_hash = sources[&7].published_harbor_sha256().unwrap();
    let file_bytes = b"# immutable dataset metric\n";
    let file = DatasetFile {
        path: "metrics/metric.py".into(),
        storage_path: "fixture/metric.py".into(),
        content_hash: format!("{:x}", Sha256::digest(file_bytes)),
    };
    let members = (0..8)
        .map(|ordinal| DatasetReleaseMember {
            ordinal,
            name: if [1, 7].contains(&ordinal) {
                "shared".into()
            } else {
                format!("unacquired-{ordinal}")
            },
            root_filter_name: None,
            source: if ordinal == 7 {
                DatasetTaskSource::Package {
                    name: "fixture/shared".into(),
                    content_hash: package_hash.clone(),
                }
            } else {
                DatasetTaskSource::Git {
                    url: "https://example.invalid/fixture.git".into(),
                    commit: "d".repeat(40),
                    path: format!("task-{ordinal}"),
                }
            },
        })
        .collect();
    let release = DatasetRelease::new(
        "fixture".into(),
        "1".into(),
        DatasetProvenance::Package {
            service: "https://example.invalid".into(),
            content_hash: "a".repeat(64),
            revision: None,
        },
        members,
        vec![file.clone()],
        vec![DatasetMetric {
            name: "mean".into(),
            kwargs: BTreeMap::new(),
        }],
    )
    .unwrap();
    let selection = release.select_ordinals(&[1, 7], None).unwrap();
    let mut receipts = Vec::new();
    for (ordinal, source) in &sources {
        let member = &release.members()[*ordinal as usize];

        let imported = HarborImporter::import_named_acquired(source.clone(), &member.name).unwrap();
        receipts.push(AcquiredDatasetMember {
            ordinal: *ordinal,
            name: member.name.clone(),
            harbor_sha256: if *ordinal == 7 {
                source.published_harbor_sha256().unwrap()
            } else {
                source.harbor_sha256().unwrap()
            },
            source_digest: source.source_digest(),
            normalized_package_digest: imported.report.normalized_digest,
        });
    }
    let lock = DatasetLockV2::new(release, selection, receipts).unwrap();
    let mut config: EvalRunConfig =
        serde_yaml::from_slice(&original.config_bytes().unwrap()).unwrap();
    let DatasetConfig::Harbor {
        tasks,
        selected_ordinals,
        fetch,
        ..
    } = &mut config.dataset
    else {
        panic!()
    };
    *tasks = vec!["shared".into(), "shared".into()];
    *selected_ordinals = Some(vec![1, 7]);
    *fetch = true; // Restore must still consume only bundle custody.
    edit(&mut config);
    let mut images: serde_json::Value =
        serde_json::from_slice(&original.prepared_images_bytes().unwrap()).unwrap();
    for (entry, receipt) in images["entries"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .zip(lock.acquired())
    {
        entry["task"] = json!(receipt.name);
        entry["source_digest"] = json!(receipt.source_digest);
        entry["normalized_package_digest"] = json!(receipt.normalized_package_digest);
    }
    let borrowed = sources
        .iter()
        .map(|(ordinal, source)| (*ordinal, source))
        .collect();
    let files = [(&file, file_bytes.as_slice())];
    let inputs = capture(CaptureRequest {
        config: serde_yaml::to_string(&config).unwrap().as_bytes(),
        lock: &lock.to_json_bytes().unwrap(),
        prepared_images: &serde_json::to_vec(&images).unwrap(),
        compose_overlays: &[],
        source_limits: HarborDatasetSourceLimits {
            bytes: 1024 * 1024,
            entries: 1000,
        },
        sources: CaptureSources::AcquiredSelection {
            sources: &borrowed,
            files: &files,
        },
    })
    .unwrap();
    drop(original);
    bootstrap.spec.input.input_manifest_sha256 = inputs.manifest_sha256();
    bootstrap.spec.execution.policy_sha256 = inputs.manifest().config().sha256.clone();
    bootstrap.spec.runtime.prepared_images_sha256 =
        inputs.manifest().prepared_images().sha256.clone();
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    (bootstrap, inputs)
}

#[test]
fn detached_v2_restore_binds_original_sparse_ordinals_and_persists_dataset_files() {
    let (mut bootstrap, inputs) = selected_fixture(|_| {});
    let expected_lock = inputs.lock_bytes().unwrap();
    let mut bytes = Vec::new();
    let receipt = aiperf_eval::source::inputs::write_archive(&inputs, &mut bytes).unwrap();
    bootstrap.spec.input.max_compressed_bytes = receipt.compressed_bytes;
    bootstrap.spec.input.max_expanded_bytes = receipt.expanded_bytes;
    bootstrap.spec.input.max_entries = receipt.entries;
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    drop(inputs);
    let restored = aiperf_eval::source::inputs::read_archive(
        aiperf_eval::source::inputs::InputFormat::V2,
        bytes.as_slice(),
        &bootstrap.spec.input,
        &receipt,
    )
    .unwrap();
    let prepared =
        PreparedControllerEvalRun::prepare(bootstrap, restored, BTreeMap::new()).unwrap();
    assert_eq!(
        prepared
            .tasks
            .iter()
            .map(|task| task.manifest.ordinal)
            .collect::<Vec<_>>(),
        [1, 7]
    );
    assert!(
        prepared
            .tasks
            .iter()
            .all(|task| task.manifest.name == "shared")
    );
    let ExecutableDatasetLock::V2(lock) = prepared.inputs.lock() else {
        panic!("V2")
    };
    assert_eq!(lock.release().members().len(), 8);
    assert_eq!(lock.release().metrics()[0].name, "mean");
    for task in &prepared.tasks {
        let receipt = lock.member(task.manifest.ordinal).unwrap();
        assert_eq!(task.manifest.source_digest, receipt.source_digest);
        assert_eq!(
            task.manifest.normalized_package_digest,
            receipt.normalized_package_digest
        );
        assert_eq!(
            task.manifest.selection_sha256,
            lock.selection().digest_sha256()
        );
    }
    let root = tempfile::tempdir().unwrap();
    let directory = root.path().join("inputs");
    prepared.persist_inputs(&directory).unwrap();
    assert_eq!(
        std::fs::read(directory.join("dataset.lock.json")).unwrap(),
        expected_lock
    );
    assert_eq!(
        std::fs::read(directory.join("dataset-files/metrics/metric.py")).unwrap(),
        b"# immutable dataset metric\n"
    );
}

#[test]
fn detached_v2_requires_exact_acquired_names_and_ordinals() {
    for case in ["name", "ordinal", "duplicate"] {
        let (bootstrap, inputs) = selected_fixture(|config| {
            let DatasetConfig::Harbor {
                tasks,
                selected_ordinals,
                ..
            } = &mut config.dataset
            else {
                panic!()
            };
            match case {
                "name" => *tasks = vec!["shared".into()],
                "ordinal" => *selected_ordinals = Some(vec![1]),
                "duplicate" => *selected_ordinals = Some(vec![1, 1]),
                _ => panic!("unexpected test case"),
            }
        });
        assert!(
            matches!(
                PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
                Err(EngineError::Preparation)
            ),
            "{case}"
        );
    }
}

#[test]
fn wrong_immutable_input_binding_never_becomes_an_engine() {
    let (mut bootstrap, inputs) = fixture();
    bootstrap.spec.input.input_manifest_sha256 = "0".repeat(64);
    bootstrap.spec_sha256 = bootstrap.spec.semantic_digest().unwrap();
    assert!(matches!(
        PreparedControllerEvalRun::prepare(bootstrap, inputs, BTreeMap::new()),
        Err(EngineError::Binding)
    ));
}
