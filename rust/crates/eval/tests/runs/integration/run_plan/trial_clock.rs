// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host clock anchoring and serialized trial identity.

use crate::model::wire::trial::clock::{TrialClock, TrialClockDomain};
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_eval::runs::run_plan::capture_trial_clock;
use std::rc::Rc;

/// The run-open capture: a virtual clock records its domain explicitly
/// with no anchor, and a real clock's anchor lands inside its own
/// bracket. The persisted member round-trips through serde (the suite's
/// typed document reads it back).
#[test]
fn capture_trial_clock_records_the_domain_and_anchor() {
    let virtual_clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
    let captured = capture_trial_clock(&virtual_clock);
    assert_eq!(captured.domain, TrialClockDomain::Virtual);
    assert_eq!(captured.utc_anchor, None);
    let encoded = serde_json::to_value(captured).expect("serializes");
    assert_eq!(encoded, serde_json::json!({ "domain": "virtual" }));

    let real_clock: Rc<dyn Clock> = RealClock::new();
    let before = real_clock.now_ns();
    let captured = capture_trial_clock(&real_clock);
    let after = real_clock.now_ns();
    assert_eq!(captured.domain, TrialClockDomain::Real);
    let anchor = captured.utc_anchor.expect("a real clock anchors");
    assert!(anchor.monotonic_ns >= before && anchor.monotonic_ns <= after);
    assert!(anchor.uncertainty_ns >= 0);
    assert!(anchor.utc_ns > 1_700_000_000_000_000_000);
    let decoded: TrialClock =
        serde_json::from_value(serde_json::to_value(captured).expect("serializes"))
            .expect("round-trips");
    assert_eq!(decoded, captured);
}
