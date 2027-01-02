// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Read-only observations of the original preflight transport owner.

use super::{AgentPresetId, Clock, PreflightError, PreflightReport, PreparedEndpointProfile, Rc};

/// The actual body bound used by the production transport.
pub const MAX_BODY_BYTES: usize = super::MAX_BODY_BYTES;
/// The actual provider-diagnostic bound.
pub const MAX_ERROR_BYTES: u64 = super::MAX_ERROR_BYTES;
/// The actual probe read-idle bound.
pub const PROBE_READ_IDLE_NS: i64 = super::PROBE_READ_IDLE_NS;
/// The actual whole-probe backstop.
pub const PROBE_BACKSTOP_NS: i64 = super::PROBE_BACKSTOP_NS;

/// Run the same prepared-profile operation without re-resolving its credential input.
pub async fn probe_prepared(
    prepared: &PreparedEndpointProfile,
    key_env: Option<&str>,
    preset: AgentPresetId,
    clock: Rc<dyn Clock>,
) -> Result<PreflightReport, PreflightError> {
    super::probe_prepared(prepared, key_env, preset, clock).await
}

/// Observe the same display-name redaction used by the error boundary.
pub fn display_name(text: &str, secret: Option<&str>) -> String {
    super::display_name(text, secret)
}

/// Observe the same diagnostic redaction used by the error boundary.
pub fn sanitized(text: &str, secret: Option<&str>) -> String {
    super::sanitized(text, secret)
}

impl PreflightReport {
    /// Observe the effective cap without mutating the protected report.
    pub fn probe_max_output_tokens_for_probe(&self) -> Option<u32> {
        self.probe_max_output_tokens
    }
    /// Observe the completed served-model readiness check.
    pub fn models_checked_for_probe(&self) -> bool {
        self.models_checked
    }
    /// Observe the original static readiness reason.
    pub fn models_check_reason_for_probe(&self) -> Option<&'static str> {
        self.models_check_reason
    }
    /// Observe whether the inference probe was attempted.
    pub fn probe_attempted_for_probe(&self) -> bool {
        self.probe_attempted
    }
    /// Observe the original inference response status.
    pub fn probe_status_for_probe(&self) -> Option<u16> {
        self.probe_status
    }
    /// Observe the original bounded content-type classification.
    pub fn probe_content_type_for_probe(&self) -> Option<&'static str> {
        self.probe_content_type
    }
    /// Observe the original retained frame count.
    pub fn probe_frame_count_for_probe(&self) -> Option<usize> {
        self.probe_frame_count
    }
    /// Observe the original authored stream classification.
    pub fn streamed_for_probe(&self) -> bool {
        self.streamed
    }
    /// Observe the original tool catalog result.
    pub fn tool_names_in_catalog_for_probe(&self) -> Option<bool> {
        self.tool_names_in_catalog
    }
    /// Observe the original tool argument result.
    pub fn tool_arguments_valid_for_probe(&self) -> Option<bool> {
        self.tool_arguments_valid
    }
    /// Observe the original usage-presence result.
    pub fn usage_reported_for_probe(&self) -> Option<bool> {
        self.usage_reported
    }
    /// Observe the original static error code.
    pub fn error_code_for_probe(&self) -> Option<&'static str> {
        self.error_code
    }
}
