// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External Driver values: the closed terminal factory selector and the
//! retained Driver allowance interpretation. Preparation, process and launch
//! authority stay in `aiperf-eval-execution`.

use std::time::Duration;

/// The sole selector admitted by the closed terminal product dispatch: the
/// retained terminal-only external factory. Owned here so admission,
/// resolution and policy layers reference one identity instead of restating
/// the literal.
pub const TERMINAL_V1_SELECTOR: &str = "terminal_v1";

/// Retained timing interpretation, distinct from a live process deadline.
/// Supplied trials retain their recorded authored cap; the product carries
/// the already resolved Agent allowance without applying the raw timeout twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExternalDriverAllowance {
    /// Supplied/scheduled trial budget remains capped by the authored Agent timeout.
    AuthoredCapped,
    /// Configuration resolved override and multiplier exactly once.
    ResolvedAgent {
        /// Effective outer Agent and Driver allowance; zero is retained until opening.
        allowance: Duration,
    },
}

impl ExternalDriverAllowance {
    /// The Driver allowance this interpretation admits for the trial's resolved
    /// `execution` budget and authored Agent timeout: the authored-capped budget,
    /// or the resolved allowance only when it equals `execution` (`None`
    /// otherwise, so a mismatched allowance is never silently applied).
    pub fn resolve(self, execution: Duration, authored: Option<Duration>) -> Option<Duration> {
        match self {
            Self::AuthoredCapped => Some(external_driver_allowance(execution, authored)),
            Self::ResolvedAgent { allowance } => (allowance == execution).then_some(allowance),
        }
    }
}

/// Caps a resolved Driver allowance by its authored Agent timeout, preserving zero.
pub fn external_driver_allowance(
    resolved_budget: Duration,
    authored_timeout: Option<Duration>,
) -> Duration {
    authored_timeout.map_or(resolved_budget, |authored| authored.min(resolved_budget))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_timeout_caps_the_resolved_budget_preserving_zero() {
        assert_eq!(
            external_driver_allowance(Duration::from_secs(30), None),
            Duration::from_secs(30)
        );
        assert_eq!(
            external_driver_allowance(Duration::from_secs(30), Some(Duration::from_secs(90))),
            Duration::from_secs(30)
        );
        assert_eq!(
            external_driver_allowance(Duration::from_secs(90), Some(Duration::from_secs(30))),
            Duration::from_secs(30)
        );
        assert_eq!(
            external_driver_allowance(Duration::ZERO, None),
            Duration::ZERO
        );
        assert_eq!(
            external_driver_allowance(Duration::ZERO, Some(Duration::from_secs(90))),
            Duration::ZERO
        );
        assert_eq!(
            external_driver_allowance(Duration::from_secs(30), Some(Duration::ZERO)),
            Duration::ZERO
        );
    }

    #[test]
    fn retained_driver_allowance_distinguishes_resolved_and_authored_caps() {
        let execution = Duration::from_secs(180);
        let authored = Some(Duration::from_secs(90));
        assert_eq!(
            ExternalDriverAllowance::AuthoredCapped.resolve(execution, authored),
            Some(Duration::from_secs(90))
        );
        assert_eq!(
            ExternalDriverAllowance::ResolvedAgent {
                allowance: execution
            }
            .resolve(execution, authored),
            Some(execution)
        );
        assert_eq!(
            ExternalDriverAllowance::ResolvedAgent {
                allowance: Duration::ZERO
            }
            .resolve(Duration::ZERO, authored),
            Some(Duration::ZERO)
        );
        assert_eq!(
            ExternalDriverAllowance::ResolvedAgent {
                allowance: Duration::from_secs(90)
            }
            .resolve(execution, authored),
            None
        );
    }
}
