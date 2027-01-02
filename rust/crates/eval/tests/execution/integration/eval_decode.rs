// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

use crate::model::core::ScoreVersion;
use crate::model::wire::verifier::RewardDocument;

#[test]
fn reward_json_accepts_harbor_empty_metrics() {
    // Harbor bf991e490394ef9c3250a6db2bc5cbda903cb4c3 accepts {} in
    // its verifier; the oracle's metrics base counts
    // that valid empty verdict as zero. Internal JSON must preserve it too.
    let reward = serde_json::from_str::<RewardDocument>(r#"{"metrics":{}}"#).unwrap();
    assert!(reward.metrics.is_empty());
    assert_eq!(reward, RewardDocument::parse(Some(b"{}"), None).unwrap());
}

#[test]
fn reward_and_score_json_reject_constructor_invalid_values() {
    assert!(serde_json::from_str::<RewardDocument>(r#"{"metrics":{"":1.0}}"#).is_err());
    assert!(
        serde_json::from_str::<ScoreVersion>(
            r#"{
            "trial_id":"attempt-1",
            "version":0,
            "evaluator":"blake3:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "evidence":[],
            "metric":"reward",
            "value":1.0,
            "rationale":"blake3:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            "predecessor":null
        }"#,
        )
        .is_err()
    );
}
