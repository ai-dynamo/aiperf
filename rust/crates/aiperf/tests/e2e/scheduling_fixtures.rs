// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared scheduling oracle cases for native-binary proof.

use serde_json::Value;

pub(super) fn fixture_case(name: &str) -> Value {
    let fixture: Value =
        serde_json::from_str(aiperf_test_support::SCHEDULING_PYTHON_62510DC2B).unwrap();
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["input"]["name"] == name)
        .unwrap_or_else(|| panic!("missing scheduling oracle case {name}"))
        .clone()
}

/// One oracle conversation as an authored `multi_turn` dataset row.
///
/// The golden records each turn's `input_length` beside its `text`. A
/// multi-turn turn sends its `text`; `input_length` is not an authored
/// multi-turn field, and aiperf rejects unknown row fields at preparation
/// (`dataset/loaders/authored_fields.rs`), so dropping it changes nothing on
/// the wire. The
/// golden itself stays as captured, and `mooncake_trace` writers, where
/// `input_length` is a real field, keep it.
pub(super) fn multi_turn_row(conversation: &Value) -> Value {
    let mut row = conversation.clone();
    for turn in row["turns"].as_array_mut().unwrap() {
        turn.as_object_mut().unwrap().remove("input_length");
    }
    row
}
