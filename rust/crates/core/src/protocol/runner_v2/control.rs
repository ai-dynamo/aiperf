// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed stdin control frames accepted after the initial `RunRequestV2`.

use serde::{Deserialize, Serialize};

/// One typed control command sent by the frontend while a run is active.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ControlV2 {
    /// Wire protocol version; must be exactly 2.
    pub protocol_version: u32,
    /// Caller-chosen correlation id echoed on the matching `control_result`.
    pub command_id: String,
    /// The requested command.
    pub command: ControlCommandV2,
}

/// The closed control-command vocabulary.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case", tag = "type")]
pub enum ControlCommandV2 {
    /// Request the same graceful cancellation as the first forwarded shutdown signal.
    Cancel,
    /// Switch a run whose GPU telemetry is configured in `summary` mode to
    /// also publish live `gpu_telemetry` events for the rest of the run.
    EnableLiveGpuTelemetry,
    /// Request one on-demand retained-memory census publication. The census
    /// runs on the engine's coordinator reactor at its next phase observation
    /// point — never on a dispatch hot path — and publishes one
    /// `memory_inventory` event (plus the untruncated artifact). A second
    /// request while one is pending reports `already_applied`. A request is
    /// serviced up to the run's final census; one arriving after the engine's
    /// last observation point may not be observed before the run ends.
    CaptureMemoryInventory,
}

/// The disposition of one applied or rejected control command.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ControlOutcomeV2 {
    Accepted,
    AlreadyApplied,
    Rejected,
}

/// Why a control command was rejected. Present exactly when the outcome is
/// `rejected`.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ControlRejectReasonV2 {
    TerminalStarted,
    CommandInFlight,
    ControlUnavailable,
    /// The run has no GPU telemetry collection to publish live.
    GpuTelemetryUnavailable,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancel_command_round_trips() {
        let control = ControlV2 {
            protocol_version: 2,
            command_id: "cmd-1".to_string(),
            command: ControlCommandV2::Cancel,
        };
        let json = serde_json::to_string(&control).unwrap();
        assert_eq!(
            json,
            r#"{"protocol_version":2,"command_id":"cmd-1","command":{"type":"cancel"}}"#
        );
        let decoded: ControlV2 = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, control);
    }

    #[test]
    fn enable_live_gpu_telemetry_round_trips() {
        let raw = r#"{"protocol_version":2,"command_id":"gpu-1","command":{"type":"enable_live_gpu_telemetry"}}"#;
        let decoded: ControlV2 = serde_json::from_str(raw).unwrap();
        assert_eq!(decoded.command, ControlCommandV2::EnableLiveGpuTelemetry);
        assert_eq!(serde_json::to_string(&decoded).unwrap(), raw);
        assert_eq!(
            serde_json::to_value(ControlRejectReasonV2::GpuTelemetryUnavailable).unwrap(),
            "gpu_telemetry_unavailable"
        );
    }

    #[test]
    fn capture_memory_inventory_round_trips() {
        let raw = r#"{"protocol_version":2,"command_id":"mem-1","command":{"type":"capture_memory_inventory"}}"#;
        let decoded: ControlV2 = serde_json::from_str(raw).unwrap();
        assert_eq!(decoded.command, ControlCommandV2::CaptureMemoryInventory);
        assert_eq!(serde_json::to_string(&decoded).unwrap(), raw);
    }

    #[test]
    fn unknown_field_is_rejected() {
        let raw =
            r#"{"protocol_version":2,"command_id":"cmd-1","command":{"type":"cancel"},"extra":1}"#;
        assert!(serde_json::from_str::<ControlV2>(raw).is_err());
    }

    #[test]
    fn unknown_command_tag_is_rejected() {
        let raw = r#"{"protocol_version":2,"command_id":"cmd-1","command":{"type":"pause"}}"#;
        assert!(serde_json::from_str::<ControlV2>(raw).is_err());
    }

    #[test]
    fn missing_command_id_is_rejected() {
        let raw = r#"{"protocol_version":2,"command":{"type":"cancel"}}"#;
        assert!(serde_json::from_str::<ControlV2>(raw).is_err());
    }
}
