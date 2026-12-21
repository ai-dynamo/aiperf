// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
use std::{collections::BTreeMap, fs, num::NonZeroUsize};

use crate::model::core::identity::{
    AgentVariantRef, EvalTaskRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
use crate::model::core::{TrialDefinition, TrialLimits};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use aiperf_eval::execution::contracts::resolved_trial::{
    EvalRunId, ModelCapacityKey, NativeGraphSuiteManifest, ResourceLeaseRequest, SuiteEntrySpec,
    SuiteResolutionError,
};

#[test]
fn resolving_a_suite_expands_repetitions_in_authored_repetition_order() {
    let first_task = native_task_fixture();
    let first_source = HarborSource::local(first_task.path().to_string_lossy()).unwrap();
    let first_imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&first_source)
        .unwrap();
    let second_task = native_task_fixture();
    fs::write(
        second_task.path().join("agent_graph.json"),
        b"{\"second\":true}\n",
    )
    .unwrap();
    let second_source = HarborSource::local(second_task.path().to_string_lossy()).unwrap();
    let second_imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&second_source)
        .unwrap();
    fs::write(
        first_task.path().join("agent_graph.json"),
        b"{\"mutated-after-import\":true}\n",
    )
    .unwrap();
    let lease = ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap();
    let first_trial = trial(first_imported.task.clone(), 7);
    let second_trial = trial(second_imported.task.clone(), 11);
    let manifest = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported(
            first_imported,
            first_trial,
            NonZeroUsize::new(2).unwrap(),
            lease.clone(),
        )
        .unwrap(),
        SuiteEntrySpec::from_imported(
            second_imported,
            second_trial,
            NonZeroUsize::new(1).unwrap(),
            lease,
        )
        .unwrap(),
    ])
    .unwrap();

    let resolved = manifest
        .resolve(EvalRunId::new(ArtifactDigest::from_bytes(b"run-one")))
        .unwrap();
    let rerun = manifest
        .resolve(EvalRunId::new(ArtifactDigest::from_bytes(b"run-two")))
        .unwrap();

    assert_eq!(resolved.manifest_digest(), &manifest.identity_digest());
    assert_eq!(
        resolved
            .trials()
            .iter()
            .map(|trial| (
                trial.manifest_index(),
                trial.repetition_index(),
                trial.trial().seed
            ))
            .collect::<Vec<_>>(),
        vec![(0, 0, 7), (0, 1, 7), (1, 0, 11)]
    );
    assert_eq!(
        resolved
            .trials()
            .iter()
            .map(|trial| trial.assignment_id().as_str())
            .collect::<Vec<_>>(),
        rerun
            .trials()
            .iter()
            .map(|trial| trial.assignment_id().as_str())
            .collect::<Vec<_>>()
    );
    assert_ne!(
        resolved.trials()[0].trial_id(),
        rerun.trials()[0].trial_id()
    );
    assert_eq!(
        resolved.trials()[0]
            .package()
            .native_graph()
            .unwrap()
            .program_source()
            .unwrap()
            .bytes(),
        b"{}\n"
    );
    assert_ne!(
        resolved.trials()[0]
            .package()
            .native_graph()
            .unwrap()
            .program_source()
            .unwrap()
            .digest(),
        resolved.trials()[2]
            .package()
            .native_graph()
            .unwrap()
            .program_source()
            .unwrap()
            .digest()
    );
}

#[test]
fn model_binding_identity_covers_url_transport_tokenizer_and_generation() {
    let baseline_task = native_task_fixture();
    let baseline = imported_binding_identities(&baseline_task);

    for change in ["url", "transport", "tokenizer", "generation"] {
        let changed_task = native_task_fixture_with_runtime_change(change);
        let changed = imported_binding_identities(&changed_task);
        assert_ne!(
            baseline.0, changed.0,
            "{change} must affect binding identity"
        );
        assert_ne!(baseline.1, changed.1, "{change} must affect capacity key");
    }
}

#[test]
fn programmatic_trial_rejects_a_foreign_task_capacity_key() {
    let first_task = native_task_fixture();
    let second_task = native_task_fixture_with_model_binding("secondary", "secondary-model");
    let importer = HarborImporter::new(&NativeSourceAcquirer);
    let first_imported = importer
        .import(&HarborSource::local(first_task.path().to_string_lossy()).unwrap())
        .unwrap();
    let second_imported = importer
        .import(&HarborSource::local(second_task.path().to_string_lossy()).unwrap())
        .unwrap();
    let foreign_key = ModelCapacityKey::from_task_binding(
        &second_imported.task,
        &second_imported
            .package
            .native_graph()
            .unwrap()
            .model_bindings()[0],
    );
    let mut weights = BTreeMap::new();
    weights.insert(foreign_key.clone(), 1);

    assert_eq!(
        SuiteEntrySpec::from_imported(
            first_imported.clone(),
            trial(first_imported.task.clone(), 7),
            NonZeroUsize::new(1).unwrap(),
            ResourceLeaseRequest::new(1, 64, weights).unwrap(),
        )
        .unwrap_err(),
        SuiteResolutionError::ForeignResourceCapacityKey {
            key: foreign_key.digest().clone(),
        }
    );
}

#[test]
fn externally_driven_single_task_resolves_with_no_model_binding() {
    let task = external_driver_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let trial = external_trial(imported.task.clone());
    let manifest = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported(
            imported,
            trial,
            NonZeroUsize::new(1).unwrap(),
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
        )
        .expect("an external single-task trial carries an explicit no-model selection"),
    ])
    .unwrap();

    let resolved = manifest
        .resolve(EvalRunId::new(ArtifactDigest::from_bytes(
            b"external-single-task",
        )))
        .unwrap();

    assert_eq!(resolved.trials().len(), 1);
    assert!(
        resolved.trials()[0]
            .scheduled_specification()
            .unwrap()
            .selected_model_binding()
            .is_none()
    );
    assert!(
        resolved.trials()[0]
            .scheduled_specification()
            .unwrap()
            .resources()
            .model_binding_units()
            .is_empty()
    );
}

#[test]
fn externally_driven_trial_rejects_repetitions() {
    let task = external_driver_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let trial = SuiteEntrySpec::from_imported(
        imported.clone(),
        external_trial(imported.task.clone()),
        NonZeroUsize::new(2).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .unwrap();

    assert_eq!(
        NativeGraphSuiteManifest::new(vec![trial]).unwrap_err(),
        SuiteResolutionError::ExternalTrialRepetitionCount { requested: 2 }
    );
}

#[test]
fn externally_driven_manifest_rejects_multiple_external_axes() {
    let task = external_driver_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let first = SuiteEntrySpec::from_imported(
        imported.clone(),
        external_trial(imported.task.clone()),
        NonZeroUsize::new(1).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .unwrap();

    assert_eq!(
        NativeGraphSuiteManifest::new(vec![first.clone(), first]).unwrap_err(),
        SuiteResolutionError::ExternalManifestTrialAxes { requested: 2 }
    );
}

#[test]
fn externally_driven_manifest_rejects_mixed_profiles() {
    let external_task = external_driver_task_fixture();
    let external_imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(external_task.path().to_string_lossy()).unwrap())
        .unwrap();
    let external = SuiteEntrySpec::from_imported(
        external_imported.clone(),
        external_trial(external_imported.task.clone()),
        NonZeroUsize::new(1).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let native_task = native_task_fixture();
    let native_imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(native_task.path().to_string_lossy()).unwrap())
        .unwrap();
    let native = SuiteEntrySpec::from_imported(
        native_imported.clone(),
        trial(native_imported.task.clone(), 11),
        NonZeroUsize::new(1).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .unwrap();

    assert_eq!(
        NativeGraphSuiteManifest::new(vec![external, native]).unwrap_err(),
        SuiteResolutionError::MixedNativeGraphProfiles
    );
}

#[test]
fn native_graph_trial_without_a_matching_model_binding_still_refuses() {
    let task = native_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();

    let error = SuiteEntrySpec::from_imported(
        imported.clone(),
        external_trial(imported.task.clone()),
        NonZeroUsize::new(1).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .expect_err("only the externally_driven profile may select no model binding");

    assert_eq!(error, SuiteResolutionError::MissingTrialModelBinding);
}

#[test]
fn suite_identity_changes_for_paired_factors_and_resource_weights() {
    let task = native_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let repetitions = NonZeroUsize::new(1).unwrap();
    let baseline = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported_with_factors(
            imported.clone(),
            trial(imported.task.clone(), 7),
            repetitions,
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
            BTreeMap::from([("prompt_set".to_owned(), "paired-a".to_owned())]),
        )
        .unwrap(),
    ])
    .unwrap();
    let factor_changed = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported_with_factors(
            imported.clone(),
            trial(imported.task.clone(), 7),
            repetitions,
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
            BTreeMap::from([("prompt_set".to_owned(), "paired-b".to_owned())]),
        )
        .unwrap(),
    ])
    .unwrap();
    let resource_changed = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported_with_factors(
            imported.clone(),
            trial(imported.task.clone(), 7),
            repetitions,
            ResourceLeaseRequest::new(2, 64, BTreeMap::new()).unwrap(),
            BTreeMap::from([("prompt_set".to_owned(), "paired-a".to_owned())]),
        )
        .unwrap(),
    ])
    .unwrap();

    assert_ne!(baseline.identity_digest(), factor_changed.identity_digest());
    assert_ne!(
        baseline.identity_digest(),
        resource_changed.identity_digest()
    );
}

#[test]
fn large_repetition_expansion_reuses_one_imported_snapshot_per_trial_axis() {
    let task = native_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let manifest = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported(
            imported.clone(),
            trial(imported.task.clone(), 7),
            NonZeroUsize::new(10_000).unwrap(),
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();

    let resolved = manifest
        .resolve(EvalRunId::new(ArtifactDigest::from_bytes(
            b"large-expansion",
        )))
        .unwrap();
    assert_eq!(resolved.trials().len(), 10_000);
    assert_eq!(
        resolved.trials()[0].package().identity_digest(),
        resolved.trials()[9_999].package().identity_digest()
    );
    assert!(
        resolved
            .trials()
            .iter()
            .all(|trial| std::ptr::eq(resolved.trials()[0].package(), trial.package()))
    );
}

/// The programmatic manifest and resolve-time expansion enforce the hard ceiling.
#[test]
fn the_hard_trial_ceiling_refuses_past_10000_on_programmatic_arms() {
    let task = native_task_fixture();
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();

    // Manifest-construction arm (`resolved_trial.rs`
    // `NativeGraphSuiteManifest::new`): more than 10,000 trial specs in one
    // manifest refuse at construction.
    let one_shot = SuiteEntrySpec::from_imported(
        imported.clone(),
        trial(imported.task.clone(), 7),
        NonZeroUsize::new(1).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .unwrap();
    assert_eq!(
        NativeGraphSuiteManifest::new(vec![one_shot; 10_001]).unwrap_err(),
        SuiteResolutionError::ManifestTrialLimitExceeded {
            requested: 10_001,
            limit: 10_000,
        }
    );

    // Resolve-time expansion arm (`resolved_trial.rs`
    // `NativeGraphSuiteManifest::resolve_with_suite_digest`): a single spec
    // whose repetitions expand past the hard ceiling refuses at resolve, even
    // though the manifest itself constructed fine.
    let expansive = SuiteEntrySpec::from_imported(
        imported.clone(),
        trial(imported.task.clone(), 7),
        NonZeroUsize::new(10_001).unwrap(),
        ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
    )
    .unwrap();
    let manifest = NativeGraphSuiteManifest::new(vec![expansive]).unwrap();
    assert_eq!(
        manifest
            .resolve(EvalRunId::new(ArtifactDigest::from_bytes(b"over-ceiling")))
            .unwrap_err(),
        SuiteResolutionError::TrialExpansionLimitExceeded {
            requested: 10_001,
            limit: 10_000,
        }
    );
}

fn trial(task: EvalTaskRef, seed: u64) -> TrialDefinition {
    TrialDefinition::new(
        task,
        AgentVariantRef::new("native-graph").unwrap(),
        ModelIdentity::new("provider-default", "example-model").unwrap(),
        seed,
        PolicyIdentity::new(ArtifactDigest::from_bytes(b"policy")),
        TrialLimits::new(30.0, 30.0).unwrap(),
        ArtifactDigest::from_bytes(b"environment"),
        ArtifactDigest::from_bytes(b"verifier"),
        RuntimeIdentity::new("native").unwrap(),
    )
    .unwrap()
}

fn external_trial(task: EvalTaskRef) -> TrialDefinition {
    TrialDefinition::new(
        task,
        AgentVariantRef::new("external-driver").unwrap(),
        ModelIdentity::new("compatibility", "opaque-driver").unwrap(),
        7,
        PolicyIdentity::new(ArtifactDigest::from_bytes(b"external-policy")),
        TrialLimits::new(30.0, 30.0).unwrap(),
        ArtifactDigest::from_bytes(b"external-environment"),
        ArtifactDigest::from_bytes(b"external-verifier"),
        RuntimeIdentity::new("external-compatibility").unwrap(),
    )
    .unwrap()
}

fn native_task_fixture_with_model_binding(binding_id: &str, model_id: &str) -> tempfile::TempDir {
    let task = native_task_fixture();
    let model_path = task.path().join("models.toml");
    let model_manifest = fs::read_to_string(&model_path)
        .unwrap()
        .replace("id = \"primary\"", &format!("id = \"{binding_id}\""))
        .replace(
            "model = \"example-model\"",
            &format!("model = \"{model_id}\""),
        );
    fs::write(model_path, model_manifest).unwrap();
    task
}

fn native_task_fixture_with_runtime_change(change: &str) -> tempfile::TempDir {
    let task = native_task_fixture();
    let model_path = task.path().join("models.toml");
    let model_manifest = fs::read_to_string(&model_path).unwrap();
    let model_manifest = match change {
        "url" => model_manifest.replace(
            "urls = [\"https://provider.example/v1\"]",
            "urls = [\"https://alternate.example/v1\"]",
        ),
        "transport" => model_manifest.replace(
            "transport_factory_id = \"http\"",
            "transport_factory_id = \"grpc\"",
        ),
        "tokenizer" => model_manifest.replace("revision = \"main\"", "revision = \"alternate\""),
        "generation" => model_manifest.replace(
            "[model_bindings.generation]\n",
            "[model_bindings.generation]\ntemperature = 0.25\n",
        ),
        _ => panic!("unsupported binding runtime change {change}"),
    };
    fs::write(model_path, model_manifest).unwrap();
    task
}

fn imported_binding_identities(task: &tempfile::TempDir) -> (ArtifactDigest, ArtifactDigest) {
    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let binding = &imported.package.native_graph().unwrap().model_bindings()[0];
    (
        binding.identity_digest(),
        ModelCapacityKey::from_task_binding(&imported.task, binding)
            .digest()
            .clone(),
    )
}

fn native_task_fixture() -> tempfile::TempDir {
    let task = tempfile::tempdir().unwrap();
    fs::create_dir_all(task.path().join("environment")).unwrap();
    fs::create_dir_all(task.path().join("tests")).unwrap();
    fs::create_dir_all(task.path().join("tools")).unwrap();
    fs::write(
        task.path().join("environment/Dockerfile"),
        b"FROM scratch\n",
    )
    .unwrap();
    fs::write(task.path().join("instruction.md"), b"Do work.\n").unwrap();
    fs::write(task.path().join("tests/test.sh"), b"exit 0\n").unwrap();
    fs::write(
        task.path().join("task.toml"),
        r#"schema_version = "1.1"

[task]
name = "example/native-graph-suite"

[native_graph]
profile = "native_graph"
program = "agent_graph.json"
model_bindings = "models.toml"
adapter_manifest = "adapters.toml"
"#,
    )
    .unwrap();
    fs::write(task.path().join("agent_graph.json"), b"{}\n").unwrap();
    fs::write(
        task.path().join("models.toml"),
        r#"[[model_bindings]]
id = "primary"
endpoint_profile_id = "provider-default"
endpoint_factory_id = "chat"
transport_factory_id = "http"
model = "example-model"
urls = ["https://provider.example/v1"]
streaming = true
request_timeout_ms = 30000
capture = "metadata"

[model_bindings.tokenizer]
type = "local"
name = "builtin"
revision = "main"
apply_chat_template = true

[model_bindings.generation]
"#,
    )
    .unwrap();
    fs::write(
        task.path().join("adapters.toml"),
        r#"[[adapters]]
id = "tool-adapter"
role = "tool"
argv = ["tools/adapter.py"]
executable = "tools/adapter.py"
"#,
    )
    .unwrap();
    fs::write(task.path().join("tools/adapter.py"), b"print('adapter')\n").unwrap();
    task
}

fn external_driver_task_fixture() -> tempfile::TempDir {
    let task = tempfile::tempdir().unwrap();
    fs::create_dir_all(task.path().join("environment")).unwrap();
    fs::create_dir_all(task.path().join("tests")).unwrap();
    fs::create_dir_all(task.path().join("tools")).unwrap();
    fs::write(
        task.path().join("environment/Dockerfile"),
        b"FROM scratch\n",
    )
    .unwrap();
    fs::write(task.path().join("instruction.md"), b"Do external work.\n").unwrap();
    fs::write(task.path().join("tests/test.sh"), b"exit 0\n").unwrap();
    fs::write(
        task.path().join("task.toml"),
        r#"schema_version = "1.1"

[task]
name = "example/external-driver-suite"

[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "refuse"
"#,
    )
    .unwrap();
    fs::write(
        task.path().join("adapters.toml"),
        r#"[[adapters]]
id = "driver-adapter"
role = "driver"
argv = ["tools/driver.sh"]
executable = "tools/driver.sh"
"#,
    )
    .unwrap();
    fs::write(task.path().join("tools/driver.sh"), b"#!/bin/sh\nexit 0\n").unwrap();
    task
}
