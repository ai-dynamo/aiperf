// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Schema-1.1 NativeGraph package resolution: reading strict manifest bytes
//! out of an acquired source snapshot into the package values owned by
//! `crate::model::wire::package`.

use std::collections::BTreeSet;

use serde::Deserialize;

use crate::model::wire::import::HarborImportError;
use crate::model::wire::package::{
    AdapterId, AdapterRole, AdapterSpec, ExternalDriverFactoryId, ModelBindingDto,
    NativeGraphPackageDraft, NativeGraphProfile, NativeGraphProgramSource, canonical_relative_path,
    invalid, missing,
};

use crate::source::import::AcquiredSource;

/// Strict authored schema-1.1 NativeGraph section.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NativeGraphSectionDto {
    profile: NativeGraphProfile,
    program: Option<String>,
    model_bindings: Option<String>,
    adapter_manifest: Option<String>,
    driver: Option<AdapterId>,
    external_driver_factory_id: Option<ExternalDriverFactoryId>,
}

/// Resolves strict manifest bytes from the acquired source snapshot only.
pub fn resolve_native_graph_package(
    source: &AcquiredSource,
    section: NativeGraphSectionDto,
) -> Result<NativeGraphPackageDraft, HarborImportError> {
    let adapter_manifest_path =
        required_relative_path("native_graph.adapter_manifest", section.adapter_manifest)?;
    let adapter_bytes = read_selected_file(source, &adapter_manifest_path)?;
    let adapter_manifest: AdapterManifestDto = decode_toml(&adapter_manifest_path, adapter_bytes)?;
    let adapters = resolve_adapters(source, adapter_manifest.adapters)?;
    let mut executable_source_paths = BTreeSet::from([adapter_manifest_path]);
    for adapter in &adapters {
        executable_source_paths.insert(adapter.executable.clone());
        executable_source_paths.extend(adapter.config.iter().cloned());
        executable_source_paths.extend(adapter.policy.iter().cloned());
    }
    match section.profile {
        NativeGraphProfile::NativeGraph => {
            if section.driver.is_some() || section.external_driver_factory_id.is_some() {
                return invalid(
                    "native_graph profile must not declare an external driver or external driver factory",
                );
            }
            if adapters
                .iter()
                .any(|adapter| adapter.role == AdapterRole::Driver)
            {
                return invalid("native_graph profile must not declare a driver adapter");
            }
            let program_path = required_relative_path("native_graph.program", section.program)?;
            let program_bytes = source.read_owned(&program_path)?;
            let program = NativeGraphProgramSource::new(program_path.clone(), program_bytes)?;
            let model_manifest_path =
                required_relative_path("native_graph.model_bindings", section.model_bindings)?;
            let model_bytes = read_selected_file(source, &model_manifest_path)?;
            let model_manifest: ModelManifestDto = decode_toml(&model_manifest_path, model_bytes)?;
            let model_bindings =
                crate::model::wire::package::resolve_model_bindings(model_manifest.model_bindings)?;
            if model_bindings.is_empty() {
                return invalid("native_graph profile requires at least one model binding");
            }
            executable_source_paths.insert(program_path);
            executable_source_paths.insert(model_manifest_path);
            NativeGraphPackageDraft::from_resolved_parts(
                NativeGraphProfile::NativeGraph,
                Some(program),
                model_bindings,
                adapters,
                None,
                None,
                executable_source_paths,
            )
        }
        NativeGraphProfile::ExternallyDriven => {
            if section.program.is_some() || section.model_bindings.is_some() {
                return invalid(
                    "externally_driven profile must not declare a graph program or model bindings",
                );
            }
            let driver = section.driver.ok_or_else(|| {
                HarborImportError::InvalidPackage(
                    "externally_driven profile requires native_graph.driver".to_owned(),
                )
            })?;
            let external_driver_factory_id =
                section.external_driver_factory_id.ok_or_else(|| {
                    HarborImportError::InvalidPackage(
                    "externally_driven profile requires native_graph.external_driver_factory_id"
                        .to_owned(),
                )
                })?;
            if adapters.len() != 1
                || adapters[0].id != driver
                || adapters[0].role != AdapterRole::Driver
            {
                return invalid(
                    "externally_driven profile requires exactly one declared driver adapter",
                );
            }
            NativeGraphPackageDraft::from_resolved_parts(
                NativeGraphProfile::ExternallyDriven,
                None,
                Vec::new(),
                adapters,
                Some(driver),
                Some(external_driver_factory_id),
                executable_source_paths,
            )
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelManifestDto {
    #[serde(default)]
    model_bindings: Vec<ModelBindingDto>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdapterManifestDto {
    #[serde(default)]
    adapters: Vec<AdapterSpecDto>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AdapterSpecDto {
    id: AdapterId,
    role: AdapterRole,
    argv: Vec<String>,
    executable: String,
    #[serde(default)]
    config: Vec<String>,
    #[serde(default)]
    policy: Vec<String>,
}

fn resolve_adapters(
    source: &AcquiredSource,
    adapters: Vec<AdapterSpecDto>,
) -> Result<Vec<AdapterSpec>, HarborImportError> {
    let mut ids = BTreeSet::new();
    let mut resolved = Vec::with_capacity(adapters.len());
    for adapter in adapters {
        if !ids.insert(adapter.id.clone()) {
            return invalid("adapter id is duplicated");
        }
        if adapter.argv.is_empty()
            || adapter
                .argv
                .iter()
                .any(|argument| argument.trim().is_empty())
        {
            return invalid("adapter.argv must be a nonempty argv");
        }
        let executable = canonical_relative_path("adapter.executable", adapter.executable)?;
        if adapter.argv.first() != Some(&executable) {
            return invalid("adapter.argv must start with adapter.executable");
        }
        read_selected_file(source, &executable)?;
        let config = resolve_adapter_paths(source, "adapter.config", adapter.config)?;
        let policy = resolve_adapter_paths(source, "adapter.policy", adapter.policy)?;
        resolved.push(AdapterSpec {
            id: adapter.id,
            role: adapter.role,
            argv: adapter.argv,
            executable,
            config,
            policy,
        });
    }
    Ok(resolved)
}

fn resolve_adapter_paths(
    source: &AcquiredSource,
    field: &str,
    paths: Vec<String>,
) -> Result<Vec<String>, HarborImportError> {
    let mut selected = BTreeSet::new();
    for path in paths {
        let path = canonical_relative_path(field, path)?;
        if !selected.insert(path.clone()) {
            return invalid(&format!("{field} contains a duplicate path"));
        }
        read_selected_file(source, &path)?;
    }
    Ok(selected.into_iter().collect())
}

fn read_selected_file<'a>(
    source: &'a AcquiredSource,
    path: &str,
) -> Result<&'a [u8], HarborImportError> {
    source.read(path)
}

fn decode_toml<T: serde::de::DeserializeOwned>(
    path: &str,
    bytes: &[u8],
) -> Result<T, HarborImportError> {
    let text = std::str::from_utf8(bytes)
        .map_err(|error| HarborImportError::InvalidPackage(format!("{path}: {error}")))?;
    toml::from_str(text)
        .map_err(|error| HarborImportError::InvalidPackage(format!("{path}: {error}")))
}

fn required_relative_path(field: &str, value: Option<String>) -> Result<String, HarborImportError> {
    canonical_relative_path(field, value.ok_or_else(|| missing(field))?)
}
