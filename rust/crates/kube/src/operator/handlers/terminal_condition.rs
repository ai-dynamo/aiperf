// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Validation-specific conditions applied by the generic controller-terminal seam.

use aiperf_core::kubernetes_contracts::status::{ConditionStatus, ConditionType};

use crate::operator::handlers::reconcile::status_builder::StatusBuilder;

/// Project an admitted, redacted validation cause without owning terminalization.
///
/// Only the exact `validation` stage changes ConfigValid. The caller owns the
/// Failed condition, phase, persistence and worker cancellation. Returns whether
/// the condition changed; replaying the same cause leaves it untouched.
pub(crate) fn apply_validation_failure(
    status: &mut StatusBuilder,
    stage: &str,
    code: &str,
    message: &str,
    now: &str,
) -> bool {
    if stage != "validation" {
        return false;
    }
    if status
        .conditions_mut()
        .get(ConditionType::ConfigValid)
        .is_some_and(|condition| {
            condition.status == ConditionStatus::False
                && condition.reason.as_deref() == Some(code)
                && condition.message.as_deref() == Some(message)
        })
    {
        return false;
    }
    status
        .conditions_mut()
        .set_false(ConditionType::ConfigValid, code, message, now);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const NOW: &str = "2026-11-04T00:00:00Z";
    const MESSAGE: &str = "grpc execution does not support enabled telemetry sidecar policies";

    #[test]
    fn validation_failure_preserves_actual_cause_without_owning_terminal_phase() {
        let mut status = StatusBuilder::new(Some(&json!({
            "phase": "Running", "conditions": [
                {"type":"ConfigValid", "status":"True", "reason":"NativeMaterialized"},
                {"type":"EndpointReachable", "status":"Unknown", "reason":"EndpointProbeNotAttempted"}
            ]
        })));
        assert!(apply_validation_failure(
            &mut status,
            "validation",
            "invalid_run",
            MESSAGE,
            NOW
        ));
        let condition = status
            .conditions_mut()
            .get(ConditionType::ConfigValid)
            .unwrap();
        assert_eq!(condition.status, ConditionStatus::False);
        assert_eq!(condition.reason.as_deref(), Some("invalid_run"));
        assert_eq!(condition.message.as_deref(), Some(MESSAGE));
        assert!(!apply_validation_failure(
            &mut status,
            "validation",
            "invalid_run",
            MESSAGE,
            "2026-11-04T00:01:00Z"
        ));
        assert!(status.conditions_mut().get(ConditionType::Failed).is_none());
        assert_eq!(
            status
                .conditions_mut()
                .get(ConditionType::EndpointReachable)
                .unwrap()
                .status,
            ConditionStatus::Unknown
        );
        let overlay = status.finalize(NOW);
        for field in ["phase", "error", "failure_stage", "failure_code"] {
            assert!(overlay.get(field).is_none(), "must not write {field}");
        }
    }

    #[test]
    fn only_exact_validation_stage_changes_condition() {
        for stage in [
            "",
            "execution",
            "benchmark",
            "preflight",
            "Validation",
            "validation ",
        ] {
            let mut status = StatusBuilder::new(None);
            assert!(!apply_validation_failure(
                &mut status,
                stage,
                "invalid_run",
                MESSAGE,
                NOW
            ));
            assert!(
                status
                    .conditions_mut()
                    .get(ConditionType::ConfigValid)
                    .is_none()
            );
        }
    }

    #[test]
    fn replay_after_restart_is_noop_but_a_different_cause_updates() {
        let persisted = json!({"conditions": [{"type":"ConfigValid", "status":"False",
            "reason":"invalid_run", "message":MESSAGE, "lastTransitionTime":NOW}]});
        let mut status = StatusBuilder::new(Some(&persisted));
        assert!(!apply_validation_failure(
            &mut status,
            "validation",
            "invalid_run",
            MESSAGE,
            "2026-11-04T00:02:00Z"
        ));
        assert!(apply_validation_failure(
            &mut status,
            "validation",
            "other_code",
            "another redacted cause",
            NOW
        ));
        assert_eq!(
            status
                .conditions_mut()
                .get(ConditionType::ConfigValid)
                .unwrap()
                .reason
                .as_deref(),
            Some("other_code")
        );
    }
}
