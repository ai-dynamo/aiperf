// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Load overlays re-validated by the runtime that executes the phase.

use crate::hosted::load::*;
use crate::hosted::*;
use aiperf_core::protocol::protocol_dto::PhaseSpec;

fn overlay(concurrency: Option<usize>, request_rate: Option<f64>) -> LoadOverlay {
    LoadOverlay {
        concurrency: concurrency.and_then(std::num::NonZeroUsize::new),
        request_rate,
    }
}

fn phase(kind: &str) -> PhaseSpec {
    let mut value = serde_json::json!({
        "name":"profiling", "type":kind, "kind":"profiling",
        "exclude_from_results":false, "concurrency":1, "requests":4
    });
    // A rate phase requires its own rate field; the other kinds deny it.
    if matches!(kind, "poisson" | "gamma" | "constant") {
        value["rate"] = 1.0.into();
    }
    serde_json::from_value::<PhaseSpec>(value).unwrap()
}

#[test]
fn scheduled_phases_accept_concurrency_and_name_the_absent_rate_knob() {
    let mut phases = [phase("concurrency")];
    apply(&overlay(Some(2), None), &mut phases).unwrap();
    assert_eq!(phases[0].concurrency(), Some(2));
    let result = apply(&overlay(None, Some(4.0)), &mut phases);
    assert!(
        matches!(result, Err(EmbedError::Unsupported { what, .. })
            if what == "load overlay request_rate"),
        "a closed-loop phase has no request-rate knob to change"
    );
}

#[test]
fn non_positive_or_non_finite_rates_are_refused() {
    for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        let result = apply(&overlay(None, Some(rate)), &mut [phase("poisson")]);
        assert!(matches!(result, Err(EmbedError::Unsupported { .. })));
    }
}
