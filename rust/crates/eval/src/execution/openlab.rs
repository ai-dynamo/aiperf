// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable native Open Lab overlay contracts.
//!
//! This module owns the suite descriptor and live-evaluation contracts for the
//! `openlab_overlay_v1` evaluation profile. Execution remains owned by the
//! existing graph, tool, and Harbor evaluation subsystems. This module owns no
//! replay route: whole-system replay lives in `aiperf eval replay`.

mod acquire;
mod preflight;
mod suite;

// Internal aliases of the acquisition and wire surfaces (including the Open Lab
// live policy) for this crate's `crate::execution::`/`super::` paths; consumers import
// `crate::source` and `crate::model::wire` directly.
pub(crate) use crate::model::wire::openlab::*;
pub(crate) use aiperf_core::digest::artifact_digest::ArtifactDigest;

pub use acquire::AcquiredOpenLabSuiteV1;
pub use preflight::{OpenLabPreflightError, OpenLabPreflightV1};
pub use suite::{
    OpenLabActionCapabilityV1, OpenLabActionPolicyV1, OpenLabCacheIsolationV1,
    OpenLabComparisonPolicyV1, OpenLabEnvironmentBindingV1, OpenLabEnvironmentClassV1,
    OpenLabMeasurementPolicyV1, OpenLabNetworkPolicyV1, OpenLabOverlayMode, OpenLabOverlaySourceV1,
    OpenLabOverlaySuiteV1, OpenLabOverlayTaskV1, OpenLabSourceExpectationsV1,
    OpenLabSourceFormatV1, OpenLabSuiteError, OpenLabVerifierBindingV1,
};
