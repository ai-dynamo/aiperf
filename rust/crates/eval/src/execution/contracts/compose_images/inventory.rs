// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original-scope image input observations, not live service or reuse authority.

use super::ComposeImageAcquisitionContext;

pub use super::ComposeImageSourceRole;
use serde::{Deserialize, Serialize};

/// Exact original resolved service context supplied by its actual source owner.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeServiceImageContext {
    /// Original service identity; no additional name-length cap is imposed here.
    pub service: String,
    /// Actual source role, including non-image provider and image-volume contexts.
    pub role: ComposeImageSourceRole,
    /// Actual resolved selector, including the provider's default name if observed.
    /// Absence must not be replaced by a guessed tag or a new acquisition.
    pub source_reference: Option<String>,
    /// Original requested platform, not an inferred selected platform.
    pub requested_platform: Option<String>,
}

/// One actually inspected container incarnation, including exited instances.
/// IDs are passive observations, not live handles or cleanup permissions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeImageInstanceObservation {
    /// Actual Compose service label, possibly unbound to the declared source.
    pub service: String,
    /// Complete actual container ID, never a prefix or name lookup request.
    pub container_id: String,
    /// Actual `.Image`, never the mutable `.Config.Image` authored selector.
    pub image_id: String,
    /// Exact observed state; this does not claim readiness or create a live handle.
    pub state: String,
}

/// Capture-time image inputs for one service, separate from runtime selection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeServiceImageInputs {
    /// Independently retained original resolved source context.
    pub context: ComposeServiceImageContext,
    /// Actual capture-time cache/instance image values, not acquisition history
    /// or proof of earlier Compose cache/platform eligibility.
    pub acquired: Vec<ComposeImageAcquisitionContext>,
    /// Every actually observed incarnation, ordered by complete container ID.
    pub instances: Vec<ComposeImageInstanceObservation>,
}

/// Original-provider observations, serializable only as a sealed descriptive
/// record. Completeness/source association and archive import remain independent
/// owning-boundary obligations.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ComposeImageInputInventory {
    /// Original queried project name, not daemon or cleanup authority.
    pub project: String,
    /// Declared source services, preserving the original supplied order.
    pub services: Vec<ComposeServiceImageInputs>,
    /// Observed project instances that did not bind to a declared service.
    /// They remain explicit; silently dropping them cannot prove full coverage.
    pub unbound_instances: Vec<ComposeImageInstanceObservation>,
}
