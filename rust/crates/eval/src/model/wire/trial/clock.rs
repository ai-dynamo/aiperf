// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Descriptive persisted trial-clock data; capture effects remain with run composition.

use aiperf_core::clock::ClockAnchorError;
use aiperf_core::clock::UtcMonotonicAnchor;

/// Original run-clock domain and optional UTC pairing.
/// An omitted clock or anchor stays unrecorded; no consumer may infer one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrialClock {
    /// The run clock's domain.
    pub domain: TrialClockDomain,
    /// The original UTC anchor, absent when not recorded. Native virtual capture
    /// omits it; imported virtual timelines may retain an authored epoch.
    /// A real capture may omit it when its read bracket exceeded the budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub utc_anchor: Option<UtcMonotonicAnchor>,
}

/// The `clock.domain` vocabulary on `trial.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrialClockDomain {
    /// A real (monotonic + wall) clock.
    Real,
    /// A virtual timeline; an imported authored-epoch anchor does not make it real.
    Virtual,
}

impl TrialClock {
    /// Revalidates existing core anchor semantics without changing the recorded domain.
    pub fn validate(&self) -> Result<(), ClockAnchorError> {
        if let Some(anchor) = self.utc_anchor {
            UtcMonotonicAnchor::new(anchor.utc_ns, anchor.monotonic_ns, anchor.uncertainty_ns)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_clock_wire_preserves_absence_virtual_epochs_and_anchor_validation() {
        for wire in [
            r#"{"domain":"real"}"#,
            r#"{"domain":"virtual"}"#,
            r#"{"domain":"virtual","utc_anchor":{"utc_ns":0,"monotonic_ns":-7,"uncertainty_ns":0}}"#,
            r#"{"domain":"real","utc_anchor":{"utc_ns":1,"monotonic_ns":-7,"uncertainty_ns":1000001}}"#,
        ] {
            let clock: TrialClock = serde_json::from_str(wire).unwrap();
            clock.validate().unwrap();
            assert_eq!(serde_json::to_string(&clock).unwrap(), wire);
        }
        let clock: TrialClock =
            serde_json::from_str(r#"{"domain":"virtual","utc_anchor":null}"#).unwrap();
        assert!(clock.utc_anchor.is_none());
        for (utc_ns, uncertainty_ns) in [(-1, 0), (0, -1)] {
            let clock = TrialClock {
                domain: TrialClockDomain::Virtual,
                utc_anchor: Some(UtcMonotonicAnchor {
                    utc_ns,
                    monotonic_ns: -7,
                    uncertainty_ns,
                }),
            };
            assert!(clock.validate().is_err());
        }
    }
}
