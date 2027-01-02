// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable controller input fixture shared by public composition proofs.

use crate::kube::deployment::contracts::{
    allocation::{AllocationSlot, SLOT_SCHEMA},
    deployment::{AIPerfEval, BOOTSTRAP_SCHEMA, EvalBootstrap, EvalRole},
};
use aiperf_eval::execution::task::harbor::BoundHarborTask;
use aiperf_eval::model::wire::import::{HarborDatasetSourceLimits, HarborImportError};
use aiperf_eval::source::import::{
    AcquiredSource, HarborSource, SourceAcquirer, acquire_source_tree,
};
use aiperf_eval::source::import::{acquire_dataset_lock, resolve_metadata_lock};
use aiperf_eval::source::inputs::{AcquiredInputs, CaptureRequest, CaptureSources, capture};
pub(super) use aiperf_test_support::scratch;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::HashMap;

struct Sources(tempfile::TempDir);
impl SourceAcquirer for Sources {
    fn acquire(&self, source: &HarborSource) -> Result<Vec<u8>, HarborImportError> {
        self.acquire_artifact(source)
            .map(|artifact| artifact.primary_bytes().to_vec())
    }
    fn acquire_artifact(&self, source: &HarborSource) -> Result<AcquiredSource, HarborImportError> {
        let HarborSource::PinnedGit { package_path, .. } = source else {
            panic!("fixture source")
        };
        acquire_source_tree(
            &self
                .0
                .path()
                .join(package_path.strip_suffix("/task.toml").unwrap()),
            "task.toml",
        )
    }
}

pub(super) fn fixture() -> (EvalBootstrap, AcquiredInputs) {
    fixture_with_endpoint("http://model.eval.svc:8000/v1")
}

pub(super) fn fixture_with_endpoint(endpoint: &str) -> (EvalBootstrap, AcquiredInputs) {
    fixture_with_compose(endpoint, &[], &[], false)
}

pub(super) fn fixture_with_compose(
    endpoint: &str,
    paths: &[&str],
    overlays: &[aiperf_eval::model::wire::task::topology::ComposeOverlay],
    force_build: bool,
) -> (EvalBootstrap, AcquiredInputs) {
    fixture_with_edit(endpoint, paths, overlays, force_build, |_, _| {})
}

pub(super) fn fixture_with_edit(
    endpoint: &str,
    paths: &[&str],
    overlays: &[aiperf_eval::model::wire::task::topology::ComposeOverlay],
    force_build: bool,
    edit: impl FnOnce(&mut serde_json::Value, &mut serde_json::Value),
) -> (EvalBootstrap, AcquiredInputs) {
    fixture_with_members(
        endpoint,
        paths,
        overlays,
        force_build,
        &[("alpha", "alpha"), ("beta", "beta")],
        "",
        edit,
    )
}

pub(super) fn fixture_with_members(
    endpoint: &str,
    paths: &[&str],
    overlays: &[aiperf_eval::model::wire::task::topology::ComposeOverlay],
    force_build: bool,
    members: &[(&str, &str)],
    task_extra: &str,
    edit: impl FnOnce(&mut serde_json::Value, &mut serde_json::Value),
) -> (EvalBootstrap, AcquiredInputs) {
    let source = Sources(scratch::tempdir());
    for name in ["alpha", "beta"] {
        let root = source.0.path().join(name);
        std::fs::create_dir_all(root.join("environment")).unwrap();
        std::fs::create_dir(root.join("tests")).unwrap();
        let mut task_config = String::from("schema_version = \"1.0\"\n");
        task_config.push_str(task_extra);
        if !overlays.is_empty() {
            task_config
                .push_str("[environment]\ndocker_image = \"registry.example/fixture:authored\"\n");
        }
        std::fs::write(root.join("task.toml"), task_config).unwrap();
        std::fs::write(
            root.join("instruction.md"),
            format!("Edit the {name} workspace.\n"),
        )
        .unwrap();
        std::fs::write(root.join("environment/Dockerfile"), "FROM scratch\n").unwrap();
        std::fs::write(root.join("tests/test.sh"), "exit 0\n").unwrap();
    }
    let url = "https://example.invalid/fixture.git";
    let members = members.iter()
        .map(|(name, path)| json!({"name":name,"git_url":url,"git_commit_id":"d".repeat(40),"path":path})).collect::<Vec<_>>();
    let registry = serde_json::to_vec(&json!([{"name":"fixture","version":"1.0","description":"synthetic composition fixture","tasks":members}])).unwrap();
    let metadata = resolve_metadata_lock(
        &registry,
        "https://example.invalid/registry.git",
        &"c".repeat(40),
        "fixture",
        "1.0",
    )
    .unwrap();
    let repositories = HashMap::from([(url.to_owned(), "fixture-source".to_owned())]);
    let limits = HarborDatasetSourceLimits {
        bytes: 1024 * 1024,
        entries: 1000,
    };
    let (lock, imported) = acquire_dataset_lock(metadata, &repositories, &source, limits).unwrap();
    let selection = lock.select(&[], None).unwrap();
    let mut entries = Vec::new();
    for (ordinal, imported_task) in imported.iter().enumerate() {
        let architecture = if lock.metadata().members()[ordinal].path() == "alpha" {
            "amd64"
        } else {
            "arm64"
        };
        let task = BoundHarborTask::bind(imported_task, &lock, &selection, ordinal as u32).unwrap();
        let config_json =
            json!({"os":"linux","architecture":architecture,"config":{"WorkingDir":"/testbed"}})
                .to_string();
        let config_digest = format!("sha256:{:x}", Sha256::digest(config_json.as_bytes()));
        let manifest_json = json!({"schemaVersion":2,"mediaType":"application/vnd.oci.image.manifest.v1+json","config":{"mediaType":"application/vnd.oci.image.config.v1+json","digest":config_digest,"size":config_json.len()},"layers":[]}).to_string();
        entries.push(json!({
            "task":task.manifest.name,"source_digest":task.manifest.source_digest,"normalized_package_digest":task.manifest.normalized_package_digest,
            "image":{"schema":"aiperf.eval.registry-image/1","repository":format!("registry.example/fixture/{architecture}"),"manifest_digest":format!("sha256:{:x}",Sha256::digest(manifest_json.as_bytes())),"config_digest":config_digest,"platform":{"os":"linux","architecture":architecture}},
            "manifest_json":manifest_json,"config_json":config_json
        }));
        if let Some(binding) = &task.verifier {
            let record = entries.last_mut().unwrap();
            let mut identity = record["image"].clone();
            identity["repository"] =
                format!("registry.example/fixture/{architecture}/checker").into();
            record["verifier"] = json!({
                "source_digest": binding.source_digest,
                "workdir": binding.workdir.as_deref().unwrap_or("/testbed"),
                "uv_is_proven": false,
                "image": identity,
                "manifest_json": record["manifest_json"],
                "config_json": record["config_json"],
            });
        }
    }
    let mut images = json!({"schema":"aiperf.eval.prepared-registry-images/1","entries":entries});
    let resource = AIPerfEval::decode(include_bytes!(
        "../../../../../contracts/kubernetes/fixtures/aiperfeval-controller-only.json"
    ))
    .unwrap();
    let mut slot: AllocationSlot = serde_json::from_value(json!({
        "schema":SLOT_SCHEMA,"name":"fixture-slot",
        "controlNamespace":{"name":"fixture-control","uid":"fixture-control-uid"},
        "workloadNamespace":{"name":"fixture-workload","uid":"fixture-workload-uid"},
        "pvc":resource.spec.storage.pvc,
        "controllerServiceAccount":"fixture-controller",
        "leaseName":"fixture-lease","progressName":"fixture-progress",
        "controllerImage":resource.spec.runtime.helper.image,"helper":resource.spec.runtime.helper,
        "taskCapacity":resource.spec.execution.task_capacity,"credentials":resource.spec.credentials,
        "results":{"url":"https://fixture-results.svc","audience":"fixture-results"}
    })).unwrap();
    let mut config = json!({
        "schema":"aiperf.eval/2",
        "dataset":{"kind":"harbor","lock":"/authored/not-opened.json","max_source_bytes":1048576,"max_source_entries":1000,"tasks":["alpha"]},
        "endpoint_profiles":{"model":{"type":"chat","urls":[endpoint],"model":"m","streaming":true}},
        "agent":{"kind":"native","preset":"aiperf-shell-v1","limits":{"model_calls":8,"wall_time_seconds":600.0},"sampling":{"temperature":0.0,"max_output_tokens":64}},
        "sandbox":{"backend":"kubernetes","extra_docker_compose":paths,"force_build":force_build,"kubernetes":{"context":"fixture-cluster","namespace":slot.workload_namespace.name,"helper":slot.helper,"prepared_images":"/authored/not-opened-images.json"}},
        "run":{}
    });
    edit(&mut config, &mut images);
    let dind_image = config["sandbox"]["kubernetes"]
        .get("dind_image")
        .map(|value| serde_json::from_value(value.clone()).unwrap());
    slot.dind_image = dind_image.clone();
    let images = serde_json::to_vec(&images).unwrap();
    let inputs = capture(CaptureRequest {
        config: &serde_yaml::to_string(&config).unwrap().into_bytes(),
        lock: &lock.to_json_bytes().unwrap(),
        prepared_images: &images,
        compose_overlays: overlays,
        sources: CaptureSources::FullRelease {
            repositories: &repositories,
            acquirer: &source,
        },
        source_limits: limits,
    })
    .unwrap();
    let mut spec = resource.spec;
    spec.runtime.dind_image = dind_image;
    spec.runtime.slot.sha256 = slot.digest().unwrap();
    spec.runtime.prepared_images_sha256 = inputs.manifest().prepared_images().sha256.clone();
    spec.input.input_manifest_sha256 = inputs.manifest_sha256();
    spec.execution.policy_sha256 = inputs.manifest().config().sha256.clone();
    let bootstrap = EvalBootstrap {
        schema: BOOTSTRAP_SCHEMA.into(),
        role: EvalRole::Controller,
        submission_namespace: "fixture-submission".into(),
        eval: crate::kube::deployment::contracts::ObjectIdentity {
            name: "fixture-eval".into(),
            uid: "fixture-eval-uid".into(),
        },
        spec_sha256: spec.semantic_digest().unwrap(),
        writer_epoch: 1,
        resume_epoch: 0,
        spec,
        slot,
    };

    (bootstrap, inputs)
}
