// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Config-v2 environment layer runs each option's declaration-owned
//! validator on the value its parser produced, not on a re-decode of the raw
//! string. `AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD` is the case that
//! distinguishes the two: its parser saturates an arbitrarily long positive
//! decimal integer to `u64::MAX`, while a raw `f64` re-parse of the same
//! digits overflows to infinity and the declared validator refuses
//! non-finite numbers.

use std::process::{Command, Output};

const OSL_MAX_TOKENS_ENV: &str = "AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD";

const CONFIG: &str = "schemaVersion: \"2.0\"\nbenchmark:\n  model: mock-model\n  endpoint: {url: http://localhost:8000, type: chat}\n  dataset: {type: synthetic, entries: 1, prompts: {isl: 8, osl: 4}}\n  phases: {type: concurrency, concurrency: 1, requests: 1}\n";

/// Run the native binary's `config expand --show-env` against [`CONFIG`] with
/// the OSL cap variable set to `value` and every variable this suite
/// references removed first.
fn expand_show_env(value: &str) -> Output {
    let directory = tempfile::tempdir().expect("create config directory");
    let path = directory.path().join("config.yaml");
    std::fs::write(&path, CONFIG).expect("write config");
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(["config", "expand", "--show-env"])
    .arg(path)
    .env_remove(OSL_MAX_TOKENS_ENV)
    .env(OSL_MAX_TOKENS_ENV, value)
    .output()
    .expect("run native config expand")
}

/// A 400-digit positive integer is far beyond `f64::MAX`. The variable's
/// parser saturates it to `u64::MAX`, and the resolved overlay must carry that
/// finite value rather than being refused as non-finite. Whitespace padding
/// and an optional leading `+` are part of the accepted grammar and must
/// behave identically.
#[test]
fn osl_mismatch_max_token_env_saturates_beyond_f64_max() {
    let digits = "9".repeat(400);
    assert!(
        digits
            .parse::<f64>()
            .expect("the raw digits parse")
            .is_infinite(),
        "the fixture must exceed f64::MAX, or it proves nothing"
    );
    let expected = format!(
        "metrics.osl_mismatch_max_tokens = {}  (source: env:{OSL_MAX_TOKENS_ENV})",
        u64::MAX as f64
    );
    for value in [
        digits.clone(),
        format!("  {digits}  "),
        format!("+{digits}"),
        format!(" \t+{digits}\n"),
    ] {
        let output = expand_show_env(&value);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "{value:?} must be accepted; stderr: {stderr}"
        );
        assert!(
            !stderr.contains("finite"),
            "{value:?} must not be refused as non-finite: {stderr}"
        );
        assert!(stdout.contains(&expected), "{value:?}: {stdout}");
    }
}
