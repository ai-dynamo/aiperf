// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable direct-terminal input fixtures shared with execution proofs.

#[cfg(unix)]
use super::PreparedTerminalRun;
use super::{
    EvalRunConfig, ImportedTask, TaskMechanismBackend, TaskMechanismFacts, TerminalTaskInputs,
};
use crate::model::wire::package::KeylessExternalDriverEndpoint;

use crate::execution::task::image::ImageEmulation;
use crate::runs::trial::images::ledger::{
    IMAGE_LEDGER_SCHEMA, ImageLedger, ImageLedgerEntry, ImageLedgerWriter, UvRecord,
    VerifierImageLedgerEntry,
};
pub(super) fn ledger_entry(
    source: &crate::execution::task::source_identity::TaskSourceIdentity,
) -> ImageLedgerEntry {
    ImageLedgerEntry {
        agent_workdir: None,
        authored_step_ordinal: None,
        schema: IMAGE_LEDGER_SCHEMA.to_owned(),
        task: source.name.clone(),
        ordinal: source.ordinal,
        lock_sha256: source.lock_sha256.clone(),
        normalized_package_digest: source.normalized_package_digest.as_str().to_owned(),
        built_image_id: format!("sha256:{}", "b".repeat(64)),
        image_id: format!("sha256:{}", "b".repeat(64)),
        os: "linux".to_owned(),
        architecture: "amd64".to_owned(),
        uv: UvRecord {
            version: None,
            path: None,
            is_proven: true,
        },
        built_size_bytes: 1,
        size_bytes: 1,
        emulation: None,
        verifier: None,
    }
}
pub(super) fn ledger_inputs(imported: ImportedTask) -> TerminalTaskInputs {
    let mut source = crate::execution::task::source_identity::TaskSourceIdentity::from_package(
        &imported,
        "locked-member",
    );
    source.ordinal = 7;
    source.lock_sha256 = "1".repeat(64);
    source.selection_sha256 = "2".repeat(64);
    source.dataset_name = "fixture".into();
    let mut entry = ledger_entry(&source);
    let metadata =
        crate::execution::task::selection::separate_verifier_metadata(&imported.package).unwrap();
    let binding = metadata.as_ref().unwrap();
    entry.verifier = Some(VerifierImageLedgerEntry {
        image_selection: None,
        compose_cache_observation: None,
        workdir: binding.workdir.clone().unwrap_or_else(|| "/".into()),
        source_digest: binding.source_digest.clone(),
        built_image_id: format!("sha256:{}", "c".repeat(64)),
        image_id: format!("sha256:{}", "c".repeat(64)),
        os: "linux".into(),
        architecture: "arm64".into(),
        uv: UvRecord {
            version: Some("unreviewed".into()),
            path: Some("/uv".into()),
            is_proven: false,
        },
        built_size_bytes: 2,
        size_bytes: 2,
        emulation: ImageEmulation::between(("linux", "arm64"), ("linux", "amd64")).unwrap(),
    });
    let root = tempfile::tempdir().unwrap();
    let path = root.path().join("images.jsonl");
    let mut writer = ImageLedgerWriter::open(&path).unwrap();
    writer.append(entry).unwrap();
    drop(writer);
    let ledger = ImageLedger::read(&path, false).unwrap();
    let prepared_images = Some(
        crate::runs::trial::images::select_prepared_images(source.clone(), metadata, &ledger, None)
            .unwrap(),
    );
    // The prepared input outlives its host ledger and must never reopen it.
    drop(root);
    TerminalTaskInputs {
        imported,
        source,
        prepared_images,
    }
}
#[cfg(unix)]
use crate::runs::run_plan::ownership::DirectRunOwner;
#[cfg(unix)]
pub(super) fn association_owner_fixture(
    prepared: &PreparedTerminalRun,
) -> (tempfile::TempDir, DirectRunOwner) {
    let root = tempfile::tempdir().unwrap();
    prepared
        .write_terminal_plan(root.path(), false, None)
        .unwrap();
    let owner = DirectRunOwner::acquire(root.path()).unwrap();
    (root, owner)
}
pub(super) fn config() -> EvalRunConfig {
    serde_json::from_value(serde_json::json!({
        "schema":"aiperf.eval/1", "dataset":{"kind":"local","path":"not-read-by-pure-assembly"},
        "endpoint_profiles":{"model-label":{"urls":["http://keyless.example/v1"],"model":"opaque-model","streaming":true}},
        "agent":{"kind":"external","model_binding":"not-read-by-pure-assembly.toml"},
        "sandbox":{"verify":"authored","verifier_egress":"authored"}
    })).unwrap()
}
pub(super) fn facts() -> TaskMechanismFacts {
    TaskMechanismFacts {
        backend: TaskMechanismBackend::Scripted,
        helper_protocol_version: crate::model::wire::task::protocol::VERSION,
        supports_agent_protocol: true,
        startup: None,
    }
}
pub(super) fn endpoint() -> KeylessExternalDriverEndpoint {
    KeylessExternalDriverEndpoint::parse("http://keyless.example/v1".into()).unwrap()
}
