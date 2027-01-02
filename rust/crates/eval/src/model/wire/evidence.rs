// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Append-only immutable evidence identities for evaluation trials: the event
//! category vocabulary and the ordered fact record. The Shared-execution
//! receipt cluster stays in `aiperf-eval-execution` until its Docker
//! image-identity field types have a model-tier owner.

use serde::{Deserialize, Serialize};

use crate::model::core::TrialId;
use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Category of one append-only evaluation evidence event.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceKind {
    /// Agent lifecycle or decision evidence.
    Agent,
    /// Model request or response evidence.
    Llm,
    /// Tool request or result evidence.
    Tool,
    /// Sandbox lifecycle or policy evidence.
    Sandbox,
    /// Materialized artifact evidence.
    Artifact,
    /// Evaluator or verifier evidence.
    Evaluator,
    /// Security-policy evidence.
    Security,
    /// Bounded observation evidence from an externally driven trial.
    External,
}

impl EvidenceKind {
    /// Returns the stable evidence-kind spelling.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::Llm => "llm",
            Self::Tool => "tool",
            Self::Sandbox => "sandbox",
            Self::Artifact => "artifact",
            Self::Evaluator => "evaluator",
            Self::Security => "security",
            Self::External => "external",
        }
    }
}

/// One ordered immutable fact emitted by an evaluation trial.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct EvidenceEvent {
    /// Trial that emitted this event.
    pub trial_id: TrialId,
    /// Monotonic sequence within the trial.
    pub sequence: u64,
    /// Typed event category.
    pub kind: EvidenceKind,
    /// Digest of the immutable event payload.
    pub payload: ArtifactDigest,
    /// Optional parent event identity.
    pub parent: Option<ArtifactDigest>,
}

impl EvidenceEvent {
    /// Creates one immutable evidence event.
    pub fn new(
        trial_id: TrialId,
        sequence: u64,
        kind: EvidenceKind,
        payload: ArtifactDigest,
        parent: Option<ArtifactDigest>,
    ) -> Self {
        Self {
            trial_id,
            sequence,
            kind,
            payload,
            parent,
        }
    }

    /// Computes the immutable identity of this event's complete contents.
    pub fn identity_digest(&self) -> ArtifactDigest {
        let parent = self.parent.as_ref().map_or("", ArtifactDigest::as_str);
        ArtifactDigest::from_bytes(
            format!(
                "trial_id={}\u{1f}sequence={}\u{1f}kind={}\u{1f}payload={}\u{1f}parent={parent}",
                self.trial_id.as_str(),
                self.sequence,
                self.kind.as_str(),
                self.payload.as_str(),
            )
            .as_bytes(),
        )
    }
}
