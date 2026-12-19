// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared test-only terminal packages; placeholder identities grant no product authority.

use crate::execution::contracts::resolved_trial::{
    EvalRunId, NativeGraphSuiteManifest, ResolvedTrial, ResourceLeaseRequest, SuiteEntrySpec,
};
use crate::model::core::identity::{
    AgentVariantRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
use crate::model::core::{TrialDefinition, TrialLimits};
use crate::source::import::{HarborImporter, HarborSource, NativeSourceAcquirer};
use aiperf_core::digest::artifact_digest::ArtifactDigest;
use std::{collections::BTreeMap, fs, num::NonZeroUsize};

/// Canonical public/Separate terminal package fixture.
pub const TERMINAL_TASK: &str = r#"schema_version = "1.1"

[task]
name = "example/external-authorization"

[native_graph]
profile = "externally_driven"
adapter_manifest = "adapters.toml"
driver = "driver-adapter"
external_driver_factory_id = "terminal_v1"
[environment]
network = "public"

[agent]
network = "public"
timeout_sec = 90.0

[verifier]
environment_mode = "separate"
timeout_sec = 30.0
"#;

/// Imports exact fixture bytes and resolves one trial in the supplied test run namespace.
pub fn terminal_fixture(
    task_toml: &str,
    run_id: &[u8],
) -> (crate::source::import::ImportedTask, ResolvedTrial) {
    terminal_fixture_with_driver(task_toml, run_id, "tools/driver.sh", b"#!/bin/sh\nexit 0\n")
}

/// Fixture variant sealing the driver adapter's package-relative executable to a
/// caller-selected path with caller-supplied bytes. The sealed container argv is
/// `"/" + executable`, so a caller can stage the executed script at exactly the
/// host path the seal names (real-transport fixtures never weaken production argv
/// derivation and never write host-global paths). The executable path is
/// serialized as a real TOML string, so any representable path is accepted.
pub fn terminal_fixture_with_driver(
    task_toml: &str,
    run_id: &[u8],
    driver_executable: &str,
    driver_bytes: &[u8],
) -> (crate::source::import::ImportedTask, ResolvedTrial) {
    let driver_executable_toml = toml::Value::String(driver_executable.to_owned()).to_string();
    let task = tempfile::tempdir().unwrap();
    fs::create_dir_all(task.path().join("environment")).unwrap();
    fs::create_dir_all(task.path().join("tests")).unwrap();
    let driver_path = task.path().join(driver_executable);
    fs::create_dir_all(driver_path.parent().unwrap()).unwrap();
    fs::write(task.path().join("environment/Dockerfile"), "FROM scratch\n").unwrap();
    fs::write(task.path().join("instruction.md"), "Do work.\n").unwrap();
    fs::write(task.path().join("tests/test.sh"), "exit 0\n").unwrap();
    fs::write(task.path().join("task.toml"), task_toml).unwrap();
    fs::write(
        task.path().join("adapters.toml"),
        format!(
            "[[adapters]]\n\
             id = \"driver-adapter\"\n\
             role = \"driver\"\n\
             argv = [{driver_executable_toml}]\n\
             executable = {driver_executable_toml}\n"
        ),
    )
    .unwrap();
    fs::write(&driver_path, driver_bytes).unwrap();

    std::fs::create_dir(task.path().join("solution")).unwrap();
    std::fs::write(
        task.path().join("solution/solve.sh"),
        b"write answer.txt 42\n",
    )
    .unwrap();

    let imported = HarborImporter::new(&NativeSourceAcquirer)
        .import(&HarborSource::local(task.path().to_string_lossy()).unwrap())
        .unwrap();
    let trial = TrialDefinition::new(
        imported.task.clone(),
        AgentVariantRef::new("external-driver").unwrap(),
        ModelIdentity::new("compatibility", "opaque-driver").unwrap(),
        7,
        PolicyIdentity::new(ArtifactDigest::from_bytes(b"policy")),
        TrialLimits::new(30.0, 30.0).unwrap(),
        ArtifactDigest::from_bytes(b"environment"),
        ArtifactDigest::from_bytes(b"verifier"),
        RuntimeIdentity::new("external").unwrap(),
    )
    .unwrap();
    let manifest = NativeGraphSuiteManifest::new(vec![
        SuiteEntrySpec::from_imported(
            imported.clone(),
            trial,
            NonZeroUsize::new(1).unwrap(),
            ResourceLeaseRequest::new(1, 64, BTreeMap::new()).unwrap(),
        )
        .unwrap(),
    ])
    .unwrap();
    let trial = manifest
        .resolve(EvalRunId::new(ArtifactDigest::from_bytes(run_id)))
        .unwrap()
        .trials()[0]
        .clone();
    (imported, trial)
}
