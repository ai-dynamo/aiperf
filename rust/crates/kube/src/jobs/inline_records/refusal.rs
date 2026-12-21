// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline records refusal types for Kubernetes jobs.

use aiperf_core::kubernetes_contracts::inline_records::InlineRecordsOwner;
use aiperf_core::model::exchange::diagnostics::{DiagnosticCode, RejectionDiagnostic};
use thiserror::Error;

/// Inline records refusal reasons.
#[derive(Clone, Copy, Debug, Error)]
#[error("inline records refusal")]
pub enum InlineRecordsRefusal {
    /// A carried source cannot be routed into an unenrolled sweep.
    #[error("inline records carriage is not supported for sweeps")]
    SweepCarriageUnsupported,
    /// The sidecar is a Kubernetes envelope contract, not bare authoring syntax.
    #[error("inlineRecords belongs to an AIPerfJob spec, not Config-v2 authoring")]
    BareCarrierPlacement,
    #[error("invalid Kubernetes inline records association")]
    Association,
    #[error("invalid Kubernetes inline records benchmark")]
    Benchmark,
    #[error("ambiguous Kubernetes inline records owner")]
    AmbiguousOwner,
    #[error("Kubernetes inline records requires at most one dataset")]
    TooManyDatasets,
    #[error("inline records conflicts with a file path")]
    Path(InlineRecordsOwner),
    #[error("inline records requires an explicit string dataset type")]
    ExplicitType(InlineRecordsOwner),
    #[error("invalid Kubernetes inline records dataset")]
    Dataset,
    #[error(
        "rendered inline records requires the associated file dataset without a competing source"
    )]
    Rendered(InlineRecordsOwner),
    #[error("invalid Kubernetes inline records owner")]
    Owner,
    #[error("stale inline records authoring survived source replacement")]
    StaleSource,
    #[error("Kubernetes encoded benchmark does not reproduce exact inline records")]
    Reproduction,
}

impl InlineRecordsRefusal {
    /// Static rule text and the closed schema selector owned by the refusal.
    pub fn diagnostic(self) -> RejectionDiagnostic {
        let (path, code) = match self {
            Self::Path(InlineRecordsOwner::Dataset) => {
                ("benchmark.dataset.path", DiagnosticCode::InvalidValue)
            }
            Self::Path(InlineRecordsOwner::Datasets) => {
                ("benchmark.datasets[0].path", DiagnosticCode::InvalidValue)
            }
            Self::ExplicitType(InlineRecordsOwner::Dataset) => {
                ("benchmark.dataset.type", DiagnosticCode::InvalidValue)
            }
            Self::ExplicitType(InlineRecordsOwner::Datasets) => {
                ("benchmark.datasets[0].type", DiagnosticCode::InvalidValue)
            }
            Self::Rendered(InlineRecordsOwner::Dataset) => {
                ("benchmark.dataset", DiagnosticCode::InvalidValue)
            }
            Self::Rendered(InlineRecordsOwner::Datasets) => {
                ("benchmark.datasets[0]", DiagnosticCode::InvalidValue)
            }
            Self::BareCarrierPlacement => ("inlineRecords", DiagnosticCode::Unsupported),
            Self::Association => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::Dataset => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::Owner => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::StaleSource => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::Reproduction => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::AmbiguousOwner => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::TooManyDatasets => ("inlineRecords", DiagnosticCode::InvalidValue),
            Self::SweepCarriageUnsupported => ("inlineRecords", DiagnosticCode::Unsupported),
            Self::Benchmark => ("inlineRecords", DiagnosticCode::InvalidValue),
        };
        RejectionDiagnostic {
            path: path.to_owned(),
            code,
            message: Some(self.to_string()),
        }
    }
}
