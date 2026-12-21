// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable evaluation identities, scores, trials, and public wire contracts.
//!
//! This is the lowest eval module: it owns no eval vocabulary below itself
//! and depends on no other eval module.

mod artifact_manifest;
pub mod harbor_format;
mod health;
pub mod identity;
mod import_report;
pub mod outcome;
mod registry;
mod score;
mod source;
mod trial;
mod trial_id;
pub mod verification;

pub use artifact_manifest::{
    ArtifactManifestError, DeclaredArtifactManifest, MaterializedArtifactManifest,
};
pub use health::{TaskHealthError, TaskHealthRecord, TaskVerdict};
pub use identity::{
    AgentVariantRef, EvalTaskId, EvalTaskRef, ModelIdentity, PolicyIdentity, RuntimeIdentity,
};
pub use import_report::{ImportDisposition, ImportReport};
pub use registry::{RegistryError, RegistryReference};
pub use score::{ScoreError, ScoreVersion};
pub use source::{EvalDatasetId, EvalDatasetManifest};
pub use trial::{TrialDefinition, TrialDefinitionError, TrialLimits};
pub use trial_id::TrialId;

/// The `aiperf.eval.trial/1` wire schema identifier.
pub const TRIAL_SCHEMA: &str = "aiperf.eval.trial/1";
