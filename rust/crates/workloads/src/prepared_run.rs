// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed prepared-run failure policy shared by scheduled and graph execution.

use aiperf_core::protocol::runner_v2::{FailureStageV2, RunDiagnosticArtifactV2};
use anyhow::{Result, ensure};

/// Typed prepared-operation failure with a coordinator-visible lifecycle stage.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("{code}: {message}")]
pub struct PreparedRunFailure {
    /// Stable failed stage.
    pub stage: FailureStageV2,
    /// Stable lowercase-snake-case diagnostic code.
    pub code: String,
    /// Secret-safe failure detail.
    pub message: String,
    /// Non-authoritative evidence that the coordinator may expose on failure.
    pub diagnostic_artifacts: Vec<RunDiagnosticArtifactV2>,
}

impl PreparedRunFailure {
    /// Construct a validated failure that must not produce a native report path.
    pub fn new(
        stage: FailureStageV2,
        code: impl Into<String>,
        message: impl Into<String>,
    ) -> Result<Self> {
        let code = code.into();
        let message = message.into();
        ensure!(
            !code.is_empty()
                && code.trim() == code
                && code
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'),
            "prepared run failure code must be lowercase snake case"
        );
        ensure!(
            !message.trim().is_empty(),
            "prepared run failure message cannot be empty"
        );
        Ok(Self {
            stage,
            code,
            message,
            diagnostic_artifacts: Vec::new(),
        })
    }

    /// Reporting-policy failure after execution produced only a diagnostic artifact.
    pub fn reporting(code: impl Into<String>, message: impl Into<String>) -> Result<Self> {
        Self::new(FailureStageV2::Reporting, code, message)
    }

    /// Attach already-persisted, content-addressed diagnostic evidence.
    pub fn with_diagnostic_artifacts(
        mut self,
        mut artifacts: Vec<RunDiagnosticArtifactV2>,
    ) -> Result<Self> {
        for artifact in &artifacts {
            let kind = artifact.kind.as_str();
            ensure!(
                !kind.is_empty()
                    && kind.trim() == kind
                    && kind.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_'
                    }),
                "diagnostic artifact kind must be lowercase snake case"
            );
            ensure!(
                artifact.relative_path.is_relative()
                    && artifact
                        .relative_path
                        .components()
                        .all(|component| matches!(component, std::path::Component::Normal(_))),
                "diagnostic artifact path must be a normalized relative path"
            );
            // The report's name is stem-derived (`<stem>_aiperf-v2.json`), so
            // matching the default literal alone would let a diagnostic artifact
            // shadow the authority under an authored export stem. The basename
            // match is deliberately depth-independent: only a root-level leaf can
            // shadow the report, but rejecting a nested `*_aiperf-v2.json` too is
            // fail-closed at a hostile boundary and costs nothing legitimate.
            let report_file_name = artifact
                .relative_path
                .file_name()
                .and_then(std::ffi::OsStr::to_str);
            ensure!(
                !report_file_name.is_some_and(|name| {
                    name == aiperf_core::model::report::export_config::DEFAULT_REPORT_NAME
                        || name.ends_with(
                            aiperf_core::model::report::export_config::REPORT_NAME_SUFFIX,
                        )
                }),
                "diagnostic artifact cannot name the authoritative native report"
            );
            let digest = artifact.content_hash.as_str();
            ensure!(
                digest.len() == "blake3:".len() + 64
                    && digest.starts_with("blake3:")
                    && digest["blake3:".len()..]
                        .bytes()
                        .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase()),
                "diagnostic artifact hash must be a tagged lowercase BLAKE3 digest"
            );
        }
        artifacts.sort_by(|left, right| {
            (&left.kind, &left.relative_path).cmp(&(&right.kind, &right.relative_path))
        });
        ensure!(
            artifacts.windows(2).all(|pair| {
                pair[0].kind != pair[1].kind || pair[0].relative_path != pair[1].relative_path
            }),
            "diagnostic artifacts must have unique kind/path identities"
        );
        self.diagnostic_artifacts = artifacts;
        Ok(self)
    }
}
