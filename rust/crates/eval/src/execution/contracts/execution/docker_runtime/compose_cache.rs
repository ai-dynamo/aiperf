// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compose preparation provenance, separate from selected image identity.

use super::DockerImageSelection;

/// The actual preparation observation method, never Harbor cache equivalence or
/// a per-service/platform eligibility proof. An absent observation stays unrecorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComposeCacheObservation {
    /// Complete supported host diagnostics supplied image-name invalidations.
    HostInvalidationObserved,
    /// No supported complete observation; physical local existence drove selection.
    PhysicalExistenceFallbackUnproven,
}

impl ComposeCacheObservation {
    /// Fixed shareable caveat; private image names and diagnostics stay in the provider.
    pub fn disclosure(self) -> &'static str {
        match self {
            Self::HostInvalidationObserved => {
                "verifier Compose cache: host image-name invalidation observed; Harbor cache equivalence and per-service platform eligibility remain unproven"
            }
            Self::PhysicalExistenceFallbackUnproven => {
                "verifier Compose cache: UNPROVEN; physical Docker-local existence fallback is not platform-cache eligibility or Harbor cache equivalence"
            }
        }
    }
}

/// Actual image selection with the independent cache-observation method.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComposeImagePreparation {
    /// Actual stopped-image Docker selection, independently validated.
    pub selection: DockerImageSelection,
    /// How preparation obtained its logical cache presence decision.
    pub cache_observation: ComposeCacheObservation,
}
