// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operation-specific result retrieval deadlines and bounded retry policy.

use aiperf_core::env::read_raw;
use anyhow::{Context, Result, ensure};
use std::time::Duration;

/// Decoded-byte ceiling for one Kubernetes result artifact or operator result
/// response, including summaries.
///
/// Pod-backed, retained-operator and operator-endpoint transports all admit
/// against this single value so their limits cannot drift apart.
pub const MAX_ARTIFACT_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Short result-listing request deadline.
///
/// @env type: f64
/// @env default: const
/// @env description: Native controller result-listing request deadline, or total retained operator listing/readiness deadline across retries, in seconds; finite (0,86400].
pub const REQUEST_TIMEOUT_ENV: &str = "AIPERF_K8S_RESULTS_REQUEST_TIMEOUT_SECONDS";
const DEFAULT_RESULTS_REQUEST_TIMEOUT_SECONDS: f64 = 30.0;

/// Bulk artifact download deadline.
///
/// @env type: f64
/// @env default: const
/// @env description: Native pod-backed artifact download deadline per attempt, or total retained operator download deadline across retries, in seconds; finite (0,86400].
pub const DOWNLOAD_TIMEOUT_ENV: &str = "AIPERF_K8S_RESULTS_DOWNLOAD_TIMEOUT_SECONDS";
const DEFAULT_RESULTS_DOWNLOAD_TIMEOUT_SECONDS: f64 = 300.0;

/// Post-terminal shutdown request deadline.
///
/// @env type: f64
/// @env default: const
/// @env description: Native controller result-retrieval shutdown request deadline in seconds; finite (0,86400].
pub const CONTROL_TIMEOUT_ENV: &str = "AIPERF_K8S_RESULTS_CONTROL_REQUEST_TIMEOUT_SECONDS";
const DEFAULT_RESULTS_CONTROL_TIMEOUT_SECONDS: f64 = 10.0;

/// Number of retries after an interrupted artifact GET.
///
/// @env type: u32
/// @env default: const
/// @env description: Native result GET retries after the initial attempt; integer 0..=20. The controller Pod UID or retained operator epoch remains pinned across retries. Retained reads retry transient connection/body failures and HTTP 5xx within the operation deadline.
pub const DOWNLOAD_RETRIES_ENV: &str = "AIPERF_K8S_RESULTS_DOWNLOAD_MAX_RETRIES";
const DEFAULT_RESULTS_DOWNLOAD_RETRIES: u32 = 2;

pub(super) struct Policy {
    pub(super) request: Duration,
    pub(super) download: Duration,
    pub(super) control: Duration,
    pub(super) retries: u32,
}

impl Policy {
    pub(super) fn load() -> Result<Self> {
        fn duration(name: &'static str, default: f64) -> Result<Duration> {
            let raw =
                read_raw(name).map_err(|_| anyhow::anyhow!("{} must be a Unicode number", name))?;
            let value = raw
                .as_deref()
                .map_or(Some(default), aiperf_core::env::parse_oracle_float)
                .filter(|value| value.is_finite() && *value > 0.0 && *value <= 86400.0)
                .with_context(|| format!("{} must be finite and in (0,86400]", name))?;
            let value = Duration::try_from_secs_f64(value)
                .context("result timeout is not representable")?;
            ensure!(!value.is_zero(), "{} is below timer precision", name);
            Ok(value)
        }
        let raw = read_raw(DOWNLOAD_RETRIES_ENV)
            .map_err(|_| anyhow::anyhow!("result download retries must be a Unicode integer"))?;
        let retries = match raw.as_deref() {
            None => DEFAULT_RESULTS_DOWNLOAD_RETRIES,
            Some(raw) => aiperf_core::env::parse_python_int(raw)
                .and_then(|value| u32::try_from(value).ok())
                .filter(|value| *value <= 20)
                .context("AIPERF_K8S_RESULTS_DOWNLOAD_MAX_RETRIES must be in 0..=20")?,
        };
        Ok(Self {
            request: duration(REQUEST_TIMEOUT_ENV, DEFAULT_RESULTS_REQUEST_TIMEOUT_SECONDS)?,
            download: duration(
                DOWNLOAD_TIMEOUT_ENV,
                DEFAULT_RESULTS_DOWNLOAD_TIMEOUT_SECONDS,
            )?,
            control: duration(CONTROL_TIMEOUT_ENV, DEFAULT_RESULTS_CONTROL_TIMEOUT_SECONDS)?,
            retries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parity_results_retries_use_shared_int_grammar() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::parity_results_retries_use_shared_int_grammar"
            ),
            &[(DOWNLOAD_RETRIES_ENV, None)],
        ) {
            return;
        }
        assert_eq!(Policy::load().unwrap().retries, 2);
        for (value, expected) in [(" 5 ", 5), ("+5", 5), ("5.0", 5), ("1_0", 10), ("-0", 0)] {
            // SAFETY: this test runs in an isolated single-test child.
            unsafe { std::env::set_var(DOWNLOAD_RETRIES_ENV, value) };
            assert_eq!(Policy::load().unwrap().retries, expected);
        }
        for value in ["", "1__0", "_2", "2_", "-1", "21", "1.5"] {
            unsafe { std::env::set_var(DOWNLOAD_RETRIES_ENV, value) };
            assert!(Policy::load().is_err(), "{value:?}");
        }
    }
}
