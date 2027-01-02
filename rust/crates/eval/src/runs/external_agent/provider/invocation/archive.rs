// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native provider archive data and the original application's publication sink.

use crate::execution::task_runtime::{CommandOutputSpool, LocalBoxFuture, PrivateRootArchive};
use crate::model::wire::task::runtime::TaskRuntimeError;

/// Provider-configured native source and its artifact-relative destination.
/// These labels carry no task, root, execution or publication authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProviderArchiveSelection {
    /// Explicit relative selection below the original held private root.
    pub source: &'static str,
    /// Native relative layout under the original application's archive destination.
    pub destination: &'static str,
}

/// Actual original-source observations; published hashes/sizes belong to the sink
/// because credential redaction can change bytes without changing native layout.
#[derive(Clone, PartialEq, Eq)]
pub struct ProviderArchiveSelectionObservation {
    /// Actual selected configured source and destination.
    pub selection: ProviderArchiveSelection,
    /// Number of validated original manifest entries.
    pub members: u64,
    /// Number of validated original payload bytes, including link targets.
    pub bytes: u64,
    /// Raw links preserved as data, not proof that their targets were archived.
    pub raw_links: u64,
    /// Missing optional selections, not unreadable or silently omitted files.
    pub missing_paths: Vec<String>,
    /// Special-node paths skipped without payload reads, not missing sessions.
    pub omitted_paths: Vec<String>,
}

/// Received original command-output observations, before safe projection.
#[derive(Clone, PartialEq, Eq)]
pub struct ProviderOutputObservation {
    /// Provider's configured native log name, not task path authority.
    pub name: &'static str,
    /// Actual original captured byte count.
    pub bytes: u64,
    /// Whether source bytes include stderr in protected-frame arrival order.
    pub includes_stderr: bool,
    /// Protected dropped/undrained tails; never inferred from the terminal code.
    pub loss: crate::model::wire::task::protocol::CommandOutputLoss,
}

/// Descriptive observations only, never a reconstructed retirement capability.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ProviderArchiveObservations {
    /// Completed source observations, including honest missing/link information.
    pub selections: Vec<ProviderArchiveSelectionObservation>,
    /// Complete original command stream, absent when never run or unavailable.
    pub output: Option<ProviderOutputObservation>,
    /// Known incomplete received stream, withheld from complete CLI artifacts.
    /// This is not missing native SDK history or uncertainty in root retirement.
    pub incomplete_output: Option<ProviderOutputObservation>,
    /// Configured source labels with proven optional local-resource absence.
    pub unavailable_sources: Vec<&'static str>,
    /// Public-only projection/publication losses, distinct from missing RAW data.
    pub public_artifact_failures: Vec<&'static str>,
}

impl std::fmt::Debug for ProviderArchiveSelectionObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderArchiveSelectionObservation")
            .field("members", &self.members)
            .field("bytes", &self.bytes)
            .field("raw_links", &self.raw_links)
            .field("missing_paths", &self.missing_paths.len())
            .field("omitted_paths", &self.omitted_paths.len())
            .finish_non_exhaustive()
    }
}
impl std::fmt::Debug for ProviderOutputObservation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderOutputObservation")
            .field("bytes", &self.bytes)
            .field("includes_stderr", &self.includes_stderr)
            .field("loss", &self.loss)
            .finish_non_exhaustive()
    }
}
impl std::fmt::Debug for ProviderArchiveObservations {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProviderArchiveObservations")
            .field("selections", &self.selections.len())
            .field("has_output", &self.output.is_some())
            .field("has_incomplete_output", &self.incomplete_output.is_some())
            .field("unavailable_sources", &self.unavailable_sources.len())
            .field(
                "public_artifact_failures",
                &self.public_artifact_failures.len(),
            )
            .finish_non_exhaustive()
    }
}

/// Content-free archive failure; source values and credentials never enter diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderArchiveError {
    /// Original runtime/transport/source failure, not an ordinary CLI exit.
    Source(TaskRuntimeError),
    /// Proven local optional capture-resource IO absence, never cleanup uncertainty.
    Unavailable,
    /// Only projected public data was lost; original RAW integrity and privacy
    /// remain established. This never grants continuation or retirement proof.
    PublicArtifact,
    /// The actual archive owner encountered a boundary or unclassified failure.
    Persistence,
}
impl std::fmt::Display for ProviderArchiveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Source(error) => write!(f, "provider native archive: {error}"),
            Self::Unavailable => f.write_str("optional provider native archive unavailable"),
            Self::PublicArtifact => f.write_str("optional provider public artifact unavailable"),
            Self::Persistence => f.write_str("provider native archive persistence failed"),
        }
    }
}
impl std::error::Error for ProviderArchiveError {}
impl ProviderArchiveError {
    /// Optional capture/publication loss, never a credential, authority, RAW
    /// integrity or root-retirement downgrade.
    #[must_use]
    pub fn is_optional_public_loss(self) -> bool {
        matches!(self, Self::Unavailable | Self::PublicArtifact)
    }
}
impl From<crate::execution::task_runtime::TaskCaptureError> for ProviderArchiveError {
    fn from(error: crate::execution::task_runtime::TaskCaptureError) -> Self {
        match error {
            crate::execution::task_runtime::TaskCaptureError::Runtime(error) => Self::Source(error),
            crate::execution::task_runtime::TaskCaptureError::Unavailable => Self::Unavailable,
        }
    }
}

/// Independent archive and retirement faults retained beside the original Agent fact.
#[derive(Debug)]
pub struct ProviderArchiveFailure {
    /// Actual archival/publication failure, if any.
    pub capture: Option<ProviderArchiveError>,
    /// Original root retirement failure or uncertainty, if any.
    pub retirement: Option<TaskRuntimeError>,
    /// Source observations retained even when a later stage failed.
    pub observations: Box<ProviderArchiveObservations>,
}
impl std::fmt::Display for ProviderArchiveFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("provider native archive or original credential-root retirement failed")
    }
}
impl std::error::Error for ProviderArchiveFailure {}
impl ProviderArchiveFailure {
    /// A public/capture loss cannot excuse actual original-root retirement failure.
    #[must_use]
    pub fn is_optional_public_loss(&self) -> bool {
        self.retirement.is_none()
            && self
                .capture
                .is_some_and(ProviderArchiveError::is_optional_public_loss)
    }
}

/// The original application's held-destination and redaction owner. It stages
/// validated native data privately without following links or dumping auth homes.
/// `finish` publishes only after the provider's actual original retirement succeeds.
pub trait ProviderArchiveSink {
    /// Preserve complete selected native layout/metadata and redact actual secrets.
    /// A successful return retains durable private custody until `finish`.
    fn preserve<'a>(
        &'a mut self,
        selection: &'a ProviderArchiveSelection,
        snapshot: &'a PrivateRootArchive,
    ) -> LocalBoxFuture<'a, Result<(), ProviderArchiveError>>;

    /// Preserve actual complete original CLI frames, without fabricating remote
    /// file metadata or reconstructing any command/root authority from data.
    fn preserve_output<'a>(
        &'a mut self,
        kind: super::super::public_output::PublicOutputKind,
        name: &'static str,
        output: &'a CommandOutputSpool,
    ) -> LocalBoxFuture<'a, Result<(), ProviderArchiveError>>;

    /// Publish privately preserved data after qualified original-root retirement,
    /// retaining honest optional absence and source-versus-publication observations.
    fn finish<'a>(
        &'a mut self,
        observations: &'a ProviderArchiveObservations,
    ) -> LocalBoxFuture<'a, Result<(), ProviderArchiveError>>;
}
