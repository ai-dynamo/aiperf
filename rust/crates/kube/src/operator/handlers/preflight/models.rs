// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Results of the operator's deployment-readiness checks.
//!
//! Ports the Python AIPerf operator's `preflight._models`. The check names, status
//! strings, and message text are user-visible contracts: the create handler
//! renders them into the AIPerfJob's `PreflightPassed`/`PreflightHasWarnings`
//! conditions and the `preflight_*` events, so they must be reproducible
//! byte-for-byte (`"; ".join(f"{check.name}: {check.message}")` over the
//! failures, `f"All {len(results.checks)} K8s pre-flight checks passed"`, and
//! the 512-character-truncated warnings summary).

use serde::{Deserialize, Serialize};

/// Status of a pre-flight check.
///
/// The lowercase string values are the contract (`CheckStatus`); they never change spelling.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckStatus {
    /// The check passed (`"pass"`).
    Pass,
    /// The check failed; blocks resource creation (`"fail"`).
    Fail,
    /// The check produced a warning; does not block (`"warn"`).
    Warn,
    /// The check was skipped (`"skip"`).
    Skip,
    /// Informational result (`"info"`).
    Info,
}

impl CheckStatus {
    /// The Python `CheckStatus` string value.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
            Self::Warn => "warn",
            Self::Skip => "skip",
            Self::Info => "info",
        }
    }
}

impl std::fmt::Display for CheckStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of a single pre-flight check (`CheckResult`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckResult {
    /// Human-readable check name.
    pub name: String,
    /// Pass/fail/warn/skip/info outcome.
    pub status: CheckStatus,
    /// Summary message describing the result.
    pub message: String,
    /// Additional detail lines for verbose output.
    #[serde(default)]
    pub details: Vec<String>,
    /// Actionable suggestions to resolve failures.
    #[serde(default)]
    pub hints: Vec<String>,
    /// Time the check took, in milliseconds, measured on the injected clock.
    #[serde(default)]
    pub duration_ms: Option<f64>,
}

impl CheckResult {
    /// A result with no details, hints, or timing (the Python dataclass
    /// defaults).
    #[must_use]
    pub fn new(name: impl Into<String>, status: CheckStatus, message: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            status,
            message: message.into(),
            details: Vec::new(),
            hints: Vec::new(),
            duration_ms: None,
        }
    }

    /// Attach actionable hints.
    #[must_use]
    pub fn with_hints(mut self, hints: Vec<String>) -> Self {
        self.hints = hints;
        self
    }

    /// Attach detail lines.
    #[must_use]
    pub fn with_details(mut self, details: Vec<String>) -> Self {
        self.details = details;
        self
    }
}

/// Aggregated results of all pre-flight checks (`PreflightResults`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreflightReport {
    /// Ordered list of individual check results: the blocking tiers in
    /// execution order, then the concurrent tier in completion order
    /// (matching `asyncio.wait`'s done-set collection in the Python checker,
    /// whose tier-3 ordering is unspecified).
    pub checks: Vec<CheckResult>,
}

impl PreflightReport {
    /// Return true if no check failed (`PreflightResults.passed`).
    #[must_use]
    pub fn passed(&self) -> bool {
        !self.checks.iter().any(|c| c.status == CheckStatus::Fail)
    }

    /// Add a check result (`PreflightResults.add`).
    pub fn add(&mut self, result: CheckResult) {
        self.checks.push(result);
    }

    /// The failed checks, in report order. The create handler renders these
    /// into the `PreflightFailed` condition message.
    pub fn failures(&self) -> impl Iterator<Item = &CheckResult> {
        self.checks.iter().filter(|c| c.status == CheckStatus::Fail)
    }

    /// The warning checks, in report order. The create handler renders these
    /// into the `PreflightHasWarnings` condition and one `preflight_warning`
    /// event per check.
    pub fn warnings(&self) -> impl Iterator<Item = &CheckResult> {
        self.checks.iter().filter(|c| c.status == CheckStatus::Warn)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The string values are the contract.
    #[test]
    fn check_status_values() {
        for (status, value) in [
            (CheckStatus::Pass, "pass"),
            (CheckStatus::Fail, "fail"),
            (CheckStatus::Warn, "warn"),
            (CheckStatus::Skip, "skip"),
            (CheckStatus::Info, "info"),
        ] {
            assert_eq!(status.as_str(), value);
            assert_eq!(status.to_string(), value);
            assert_eq!(
                serde_json::to_string(&status).unwrap(),
                format!("\"{value}\"")
            );
        }
    }

    #[test]
    fn empty_results_passed() {
        assert!(PreflightReport::default().passed());
    }

    #[test]
    fn passed_true_when_all_pass() {
        let mut results = PreflightReport::default();
        results.add(CheckResult::new("a", CheckStatus::Pass, "ok"));
        results.add(CheckResult::new("b", CheckStatus::Warn, "watch out"));
        results.add(CheckResult::new("c", CheckStatus::Info, "fyi"));
        assert!(results.passed());
    }

    #[test]
    fn passed_false_when_any_fail() {
        let mut results = PreflightReport::default();
        results.add(CheckResult::new("a", CheckStatus::Pass, "ok"));
        results.add(CheckResult::new("b", CheckStatus::Fail, "broken"));
        assert!(!results.passed());
    }

    #[test]
    fn add_appends_to_checks() {
        let mut results = PreflightReport::default();
        let r1 = CheckResult::new("a", CheckStatus::Pass, "ok");
        let r2 = CheckResult::new("b", CheckStatus::Fail, "bad");
        results.add(r1.clone());
        results.add(r2.clone());
        assert_eq!(results.checks, vec![r1, r2]);
    }

    #[test]
    fn check_result_defaults() {
        let r = CheckResult::new("test", CheckStatus::Pass, "msg");
        assert!(r.details.is_empty());
        assert!(r.hints.is_empty());
        assert_eq!(r.duration_ms, None);
    }

    #[test]
    fn check_result_full_construction() {
        let r = CheckResult::new("test", CheckStatus::Fail, "bad")
            .with_details(vec!["d1".to_owned()])
            .with_hints(vec!["h1".to_owned()]);
        let r = CheckResult {
            duration_ms: Some(42.0),
            ..r
        };
        assert_eq!(r.name, "test");
        assert_eq!(r.status, CheckStatus::Fail);
        assert_eq!(r.details, ["d1"]);
        assert_eq!(r.hints, ["h1"]);
        assert_eq!(r.duration_ms, Some(42.0));
    }

    /// The create-handler contract: failure/warning partitioning in report
    /// order.
    #[test]
    fn failures_and_warnings_partition() {
        let mut results = PreflightReport::default();
        results.add(CheckResult::new("a", CheckStatus::Pass, "ok"));
        results.add(CheckResult::new("b", CheckStatus::Fail, "broken"));
        results.add(CheckResult::new("c", CheckStatus::Warn, "watch out"));
        results.add(CheckResult::new("d", CheckStatus::Fail, "also broken"));
        results.add(CheckResult::new("e", CheckStatus::Skip, "skipped"));
        let failures: Vec<&str> = results.failures().map(|c| c.name.as_str()).collect();
        assert_eq!(failures, ["b", "d"]);
        let warnings: Vec<&str> = results.warnings().map(|c| c.name.as_str()).collect();
        assert_eq!(warnings, ["c"]);
    }
}
