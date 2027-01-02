// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Open LAB execution-state wire vocabulary, independent of live execution.

use aiperf_eval::execution::contracts::execution::OpenLabExecutionState;

#[test]
fn execution_state_uses_the_exact_snake_case_wire_vocabulary() {
    for (state, wire) in [
        (OpenLabExecutionState::Completed, "completed"),
        (OpenLabExecutionState::Failed, "failed"),
        (OpenLabExecutionState::Cancelled, "cancelled"),
        (OpenLabExecutionState::Truncated, "truncated"),
    ] {
        assert_eq!(serde_json::to_value(state).expect("serialize state"), wire);
        let bytes = serde_json::to_vec(&state).expect("serialize state bytes");
        assert_eq!(
            serde_json::from_slice::<OpenLabExecutionState>(&bytes).expect("roundtrip state"),
            state
        );
    }
    assert_ne!(
        OpenLabExecutionState::Completed,
        OpenLabExecutionState::Failed
    );
    assert_ne!(
        OpenLabExecutionState::Cancelled,
        OpenLabExecutionState::Truncated
    );
}

#[test]
fn execution_state_refuses_non_wire_spellings() {
    for rejected in [
        "",
        "complete",
        "Completed",
        "CANCELLED",
        "truncated_",
        "timeout",
    ] {
        assert!(
            serde_json::from_str::<OpenLabExecutionState>(&format!("\"{rejected}\"")).is_err(),
            "{rejected:?} is not an admitted execution-state wire name"
        );
    }
}
