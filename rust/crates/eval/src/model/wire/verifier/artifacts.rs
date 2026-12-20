// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Exact artifact declarations for an isolated verifier handoff.

use std::{
    collections::BTreeSet,
    fmt::{self, Display, Formatter},
    path::{Component, Path},
};

use aiperf_core::digest::artifact_digest::ArtifactDigest;

/// Exact artifact paths and immutable contents available to an isolated verifier.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclaredArtifactTransfer {
    artifacts: Vec<(String, ArtifactDigest)>,
}

impl DeclaredArtifactTransfer {
    /// Creates a transfer containing only absolute, explicitly declared artifact paths.
    pub fn new(artifacts: Vec<(&str, ArtifactDigest)>) -> Result<Self, ArtifactTransferError> {
        let mut declared = Vec::with_capacity(artifacts.len());
        let mut paths = BTreeSet::new();
        for (path, digest) in artifacts {
            let path = normalize_artifact_path(path)?;
            if !paths.insert(path.clone()) {
                return Err(ArtifactTransferError::DuplicatePath(path));
            }
            declared.push((path, digest));
        }
        Ok(Self {
            artifacts: declared,
        })
    }

    /// Returns the complete declared artifact transfer, excluding workspace state.
    pub fn artifacts(&self) -> &[(String, ArtifactDigest)] {
        &self.artifacts
    }
}

fn normalize_artifact_path(path: &str) -> Result<String, ArtifactTransferError> {
    let parsed = Path::new(path);
    if !parsed.is_absolute() || parsed == Path::new("/") {
        return Err(ArtifactTransferError::InvalidPath(path.to_owned()));
    }
    if parsed.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::CurDir | Component::Prefix(_)
        )
    }) {
        return Err(ArtifactTransferError::InvalidPath(path.to_owned()));
    }
    Ok(format!(
        "/{}",
        parsed
            .components()
            .filter_map(|component| match component {
                Component::Normal(segment) => Some(segment.to_string_lossy().into_owned()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("/")
    ))
}

/// Invalid artifact declaration for a verifier handoff.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArtifactTransferError {
    /// Artifact paths must be absolute, non-root, and free from traversal.
    InvalidPath(String),
    /// Artifact paths must identify exactly one immutable artifact.
    DuplicatePath(String),
}

impl Display for ArtifactTransferError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPath(path) => {
                write!(
                    formatter,
                    "artifact path must be absolute and isolated: {path:?}"
                )
            }
            Self::DuplicatePath(path) => write!(formatter, "artifact path is duplicated: {path:?}"),
        }
    }
}

impl std::error::Error for ArtifactTransferError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn digest(label: &str) -> ArtifactDigest {
        ArtifactDigest::from_bytes(label.as_bytes())
    }

    /// Absolute paths are accepted verbatim and normalized
    /// (redundant separators and inert `.` components collapse), in
    /// declaration order.
    #[test]
    fn absolute_paths_are_accepted_and_normalized_in_order() {
        let transfer = DeclaredArtifactTransfer::new(vec![
            ("/logs/verifier/reward.json", digest("a")),
            ("/logs//verifier//stdout.txt", digest("b")),
            ("/logs/./verifier/stderr.txt", digest("c")),
        ])
        .unwrap();
        assert_eq!(
            transfer.artifacts(),
            &[
                ("/logs/verifier/reward.json".to_owned(), digest("a")),
                ("/logs/verifier/stdout.txt".to_owned(), digest("b")),
                ("/logs/verifier/stderr.txt".to_owned(), digest("c")),
            ]
        );
    }

    /// Relative paths, the filesystem root, and the traversal
    /// shapes (`..`, Windows prefixes) refuse without a transfer. (`.`
    /// inside an absolute path is not traversal — `Path::components`
    /// normalizes it away before admission, pinned above.)
    #[test]
    fn relative_root_and_traversal_paths_refuse() {
        for path in [
            "logs/verifier/reward.json",
            "./logs/reward.json",
            "/",
            "/logs/../private/reward.json",
            "/..",
            "C:\\verifier\\reward.json",
        ] {
            assert!(
                matches!(
                    DeclaredArtifactTransfer::new(vec![(path, digest("a"))]),
                    Err(ArtifactTransferError::InvalidPath(_))
                ),
                "{path:?} must refuse"
            );
        }
    }

    /// A duplicated declaration refuses — including duplicates
    /// that only exist after separator normalization — and the error names
    /// the offending path.
    #[test]
    fn duplicate_paths_refuse_including_normalized_collisions() {
        let error = DeclaredArtifactTransfer::new(vec![
            ("/logs/reward.json", digest("a")),
            ("/logs/reward.json", digest("b")),
        ])
        .unwrap_err();
        assert_eq!(
            error,
            ArtifactTransferError::DuplicatePath("/logs/reward.json".to_owned())
        );

        let error = DeclaredArtifactTransfer::new(vec![
            ("/logs/reward.json", digest("a")),
            ("/logs//reward.json", digest("b")),
        ])
        .unwrap_err();
        assert_eq!(
            error,
            ArtifactTransferError::DuplicatePath("/logs/reward.json".to_owned())
        );
    }

    /// An empty transfer is explicit and valid.
    #[test]
    fn an_empty_transfer_is_explicit() {
        let transfer = DeclaredArtifactTransfer::new(vec![]).unwrap();
        assert!(transfer.artifacts().is_empty());
    }
}
