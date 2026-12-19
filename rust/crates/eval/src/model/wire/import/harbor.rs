// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Harbor import failure vocabulary shared by package resolution and
//! source acquisition. The importer itself stays in `aiperf-eval-execution`.
//!
//! Temporary model-tier host pending the planned `eval-model` fold.

use std::fmt::{self, Display, Formatter};

use crate::model::core::{ImportDisposition, ImportReport};

/// Typed failure of a Harbor-compatible import before environment provisioning.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HarborImportError {
    /// Source could not be acquired.
    Unavailable(String),
    /// Source reference was malformed.
    InvalidSource(&'static str),
    /// Source bytes did not satisfy the supported native task contract.
    InvalidPackage(String),
    /// A recognized Harbor manifest field has semantics the native plan cannot enforce.
    UnsupportedManifestField {
        /// The field.
        field: String,
        /// The reason.
        reason: &'static str,
    },
    /// Package semantics are unsupported and must not proceed to provisioning.
    Unsupported(ImportReport),
}

impl HarborImportError {
    /// Returns the importer disposition when this error contains a report.
    pub const fn disposition(&self) -> Option<ImportDisposition> {
        match self {
            Self::Unsupported(report) => Some(report.disposition),
            Self::Unavailable(_)
            | Self::InvalidSource(_)
            | Self::InvalidPackage(_)
            | Self::UnsupportedManifestField { .. } => None,
        }
    }
}

impl Display for HarborImportError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(location) => write!(formatter, "source {location:?} is unavailable"),
            Self::InvalidSource(field) => write!(formatter, "invalid Harbor source {field}"),
            Self::InvalidPackage(reason) => write!(formatter, "invalid Harbor package: {reason}"),
            Self::UnsupportedManifestField { field, reason } => {
                write!(
                    formatter,
                    "unsupported Harbor manifest field {field}: {reason}"
                )
            }
            Self::Unsupported(_) => formatter.write_str("unsupported Harbor package semantics"),
        }
    }
}

impl std::error::Error for HarborImportError {}
