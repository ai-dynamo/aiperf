// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bind original-provider observations without replaying acquisition or startup.

use std::collections::{BTreeMap, BTreeSet};

use crate::execution::Deadline;
use crate::execution::contracts::compose_images::ComposeImageAcquisitionContext;
use crate::execution::contracts::compose_images::inventory::ComposeImageInputInventory;
use crate::execution::contracts::compose_images::inventory::ComposeImageSourceRole;
use crate::execution::contracts::compose_images::inventory::ComposeServiceImageContext;
use crate::execution::contracts::compose_images::inventory::ComposeServiceImageInputs;
use crate::execution::contracts::execution::DockerRuntime;
use crate::model::wire::execution_error::EvalExecutionError;
use crate::model::wire::image::is_sha256_digest;
use crate::model::wire::image::is_sha256_hex;

/// Observe capture-time image values under the caller's actual original provider
/// and exact resolved project/service/selector/sample context, before close.
/// The caller must not replace an Agent/DinD venue with host Docker.
///
/// Cache lookup is not recorded `ensureImagesExists` eligibility or proof of a
/// prior build/pull choice. Missing references stay absent; no default name,
/// platform, image-native directory, probe or live handle is invented. This narrow
/// data view is not provider-role/image-volume closure, archive/import proof,
/// original association, quiescence, cleanup authority or Fresh admission.
pub fn observe_original_compose_image_inputs(
    runtime: &dyn DockerRuntime,
    project: &str,
    contexts: &[ComposeServiceImageContext],
    deadline: &Deadline,
) -> Result<ComposeImageInputInventory, EvalExecutionError> {
    let invalid = || EvalExecutionError::InvalidRecipe("original Compose image input binding");
    if project.is_empty() || project.contains('\0') {
        return Err(invalid());
    }
    let mut positions = BTreeMap::new();
    for (index, context) in contexts.iter().enumerate() {
        if context.service.is_empty()
            || context
                .source_reference
                .as_ref()
                .is_some_and(|value| value.is_empty() || value.contains('\0'))
            || context
                .requested_platform
                .as_ref()
                .is_some_and(|value| value.contains('\0'))
            || positions.insert(context.service.as_str(), index).is_some()
        {
            return Err(invalid());
        }
    }
    let mut instances = runtime.observe_compose_image_instances(project, deadline.remaining()?)?;
    let mut seen = BTreeSet::new();
    for instance in &instances {
        if !is_sha256_hex(&instance.container_id)
            || !is_sha256_digest(&instance.image_id)
            || instance.state.is_empty()
            || !seen.insert(instance.container_id.as_str())
        {
            return Err(invalid());
        }
    }
    drop(seen);
    instances.sort_by(|a, b| (&a.service, &a.container_id).cmp(&(&b.service, &b.container_id)));
    let api_version = runtime.image_archive_daemon_api_version(deadline.remaining()?)?;
    if api_version.is_empty() || api_version.chars().any(char::is_control) {
        return Err(invalid());
    }
    let mut services = Vec::new();
    for context in contexts {
        let mut acquired = BTreeSet::new();
        // Provider-backed roles have no image/build source: their source
        // reference can be a provider name, never evidence for a local cache
        // lookup. Observed container instances below still record genuinely
        // inspected images for every role.
        if !matches!(context.role, ComposeImageSourceRole::ProviderBacked)
            && let Some(reference) = &context.source_reference
            && let Some(image) = runtime.lookup_local_image(reference, deadline.remaining()?)?
        {
            if !is_sha256_digest(image.image_id()) {
                return Err(invalid());
            }
            acquired.insert(image.image_id().to_owned());
        }
        services.push(ComposeServiceImageInputs {
            context: context.clone(),
            acquired: acquired
                .into_iter()
                .map(|image_id| ComposeImageAcquisitionContext {
                    image_id,
                    requested_platform: context.requested_platform.clone(),
                    daemon_api_version: Some(api_version.clone()),
                })
                .collect(),
            instances: Vec::new(),
        });
    }
    let mut unbound_instances = Vec::new();
    for instance in instances {
        deadline.remaining()?;
        let Some(index) = positions.get(instance.service.as_str()) else {
            unbound_instances.push(instance);
            continue;
        };
        let service = &mut services[*index];
        if !service
            .acquired
            .iter()
            .any(|value| value.image_id == instance.image_id)
        {
            service.acquired.push(ComposeImageAcquisitionContext {
                image_id: instance.image_id.clone(),
                requested_platform: service.context.requested_platform.clone(),
                daemon_api_version: Some(api_version.clone()),
            });
        }
        service.instances.push(instance);
    }
    for service in &mut services {
        service.acquired.sort_by(|a, b| a.image_id.cmp(&b.image_id));
    }
    deadline.remaining()?;
    Ok(ComposeImageInputInventory {
        project: project.into(),
        services,
        unbound_instances,
    })
}

#[cfg(test)]
#[path = "image_inventory_tests.rs"]
mod tests;
