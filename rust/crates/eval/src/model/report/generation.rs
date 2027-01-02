// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Immutable, allowlisted public report-generation vocabulary.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Version of a public generation manifest.
pub const GENERATION_SCHEMA: &str = "aiperf.eval.report-generation/1";
/// Version of the atomically advanced current-generation pointer.
pub const POINTER_SCHEMA: &str = "aiperf.eval.report-pointer/1";
/// Projection implementation identity, independent of generation numbering.
pub const PROJECTOR: &str = "aiperf.eval.public-report/1";

/// The only artifacts eligible for public report publication.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PublicMember {
    /// The redacted structured report.
    #[serde(rename = "report.json")]
    ReportJson,
    /// The redacted human-readable report.
    #[serde(rename = "report.md")]
    ReportMarkdown,
}

impl PublicMember {
    /// Fixed public filename; never an authored path.
    pub const fn filename(self) -> &'static str {
        match self {
            Self::ReportJson => "report.json",
            Self::ReportMarkdown => "report.md",
        }
    }
}

/// Content-addressed public bytes. Digests are bare lowercase SHA-256 hex.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PublicBlob {
    /// Exact byte count.
    pub bytes: u64,
    /// Exact content SHA-256.
    pub sha256: String,
}

/// A protected journal prefix observed by the report projector.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JournalPrefix {
    /// Zero for the original journal; positive for regrade journals.
    pub generation: u32,
    /// Exact observed prefix size and digest, not a claim that the journal closed.
    pub content: PublicBlob,
}

/// Stable inputs to a report projection. No task identities, credentials or paths.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectionIdentity {
    /// Must equal [`PROJECTOR`].
    pub projector: String,
    /// Rendering executable version, since the report embeds the current AIPerf version.
    pub rendering_version: String,
    /// Digest of accepted trial metadata and optional eligibility consumed by the projector.
    pub auxiliary_sha256: String,
    /// Protected plan digest; its bytes are never published.
    pub plan_sha256: String,
    /// Ordered journal prefixes consumed by this projection.
    pub journal_prefixes: Vec<JournalPrefix>,
    /// Complete public report pair, stored by content address.
    pub members: BTreeMap<PublicMember, PublicBlob>,
}

/// Immutable publication manifest. Publication alone never establishes a result seal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportGeneration {
    /// Must equal [`GENERATION_SCHEMA`].
    pub schema: String,
    /// Stable ordinal reserved before publication; gaps are permitted.
    pub generation: u64,
    /// Inputs and exact public output bytes.
    pub projection: ProjectionIdentity,
}

impl ReportGeneration {
    /// Validates bounded, path-free manifest structure before following any digest.
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.schema != GENERATION_SCHEMA
            || self.projection.projector != PROJECTOR
            || self.projection.rendering_version.is_empty()
            || self.projection.rendering_version.len() > 128
            || !self.projection.rendering_version.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'+' | b'_')
            })
            || !is_sha256(&self.projection.auxiliary_sha256)
            || !is_sha256(&self.projection.plan_sha256)
            || self.projection.journal_prefixes.is_empty()
            || self.projection.journal_prefixes.len() > 1024
            || self.projection.members.len() != 2
            || !self
                .projection
                .members
                .contains_key(&PublicMember::ReportJson)
            || !self
                .projection
                .members
                .contains_key(&PublicMember::ReportMarkdown)
        {
            return Err("invalid report generation identity");
        }
        let mut previous = None;
        for prefix in &self.projection.journal_prefixes {
            if previous.is_some_and(|value| prefix.generation <= value)
                || previous.is_none() && prefix.generation != 0
                || !is_sha256(&prefix.content.sha256)
                || prefix.content.bytes == 0
                || prefix.content.bytes > 1 << 30
            {
                return Err("invalid report journal prefix");
            }
            previous = Some(prefix.generation);
        }
        for member in self.projection.members.values() {
            if !is_sha256(&member.sha256) || member.bytes == 0 {
                return Err("invalid public report member");
            }
        }
        Ok(())
    }
}

/// Digest-bound current generation, atomically advanced only after full publication.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReportPointer {
    /// Must equal [`POINTER_SCHEMA`].
    pub schema: String,
    /// Immutable generation ordinal.
    pub generation: u64,
    /// SHA-256 of the exact serialized manifest bytes.
    pub manifest_sha256: String,
}

/// Whether a value is exactly one bare lowercase SHA-256 digest.
pub fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}
