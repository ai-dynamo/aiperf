// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Changed retry-schema acceptance against its owning typed policy.

use aiperf_core::config::model::agent::AgentRetryConfig;
use serde_json::{Value, json};

#[test]
fn direct_retry_schema_matches_typed_policy_boundaries() {
    let schema: Value = serde_json::from_str(include_str!(
        "../../../../contracts/runner/v2/benchmark-run.schema.json"
    ))
    .unwrap();
    let validator = jsonschema::validator_for(&json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$defs": schema["$defs"],
        "anyOf": [{ "$ref": "#/$defs/AgentRetryConfig" }, { "type": "null" }]
    }))
    .unwrap();
    let authoring: Value =
        serde_json::from_str(include_str!("../../config-schema/benchmark/agent.json")).unwrap();
    let authoring =
        jsonschema::validator_for(&authoring["anyOf"][0]["properties"]["retry"]).unwrap();
    for spelling in ["max_attempts", "maxAttempts"] {
        for trials in [json!(1), json!(3), json!(u32::MAX)] {
            let value = json!({spelling: trials});
            assert!(validator.is_valid(&value), "direct: {value}");
            assert!(
                serde_json::from_value::<Option<AgentRetryConfig>>(json!({
                    "max_attempts": trials
                }))
                .is_ok()
            );
            assert_eq!(
                authoring.is_valid(&value),
                spelling == "max_attempts",
                "the authoring schema advertises the canonical snake-case key"
            );
        }
        for trials in [
            json!(0),
            json!(-1),
            json!(1.5),
            Value::Null,
            json!(u64::from(u32::MAX) + 1),
            json!("unbounded"),
        ] {
            let value = json!({spelling: trials});
            assert!(!validator.is_valid(&value), "direct: {value}");
            assert!(!authoring.is_valid(&value), "authoring: {value}");
            assert!(
                serde_json::from_value::<Option<AgentRetryConfig>>(json!({
                    "max_attempts": trials
                }))
                .is_err()
            );
        }
    }
    for value in [
        json!({}),
        json!({"max_attempts": 3, "unbounded": true}),
        json!({"max_attempts": 3, "maxAttempts": 3}),
        json!({"max_attempts": 1, "maxAttempts": 3}),
    ] {
        assert!(!validator.is_valid(&value), "direct: {value}");
        assert!(!authoring.is_valid(&value), "authoring: {value}");
        assert!(serde_json::from_value::<Option<AgentRetryConfig>>(value).is_err());
    }
    assert!(validator.is_valid(&Value::Null));
    assert!(authoring.is_valid(&Value::Null));
    assert!(
        serde_json::from_value::<Option<AgentRetryConfig>>(Value::Null)
            .unwrap()
            .is_none()
    );
}
