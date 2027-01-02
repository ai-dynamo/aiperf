// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actionable, value-free controller-input refusals at the real CLI boundary.
//!
//! The mounted carrier is a bare canonical `BenchmarkRun` or an explicitly
//! versioned controller projection, never a `RunRequestV2` wrapper. Incompatible
//! inputs must fail before bootstrap with deployment guidance. The value-free
//! decode contract forbids raw
//! authored values and map keys in those diagnostics; it does not require
//! echoing an input's version or a particular synonym for version skew.

use std::fs;
use std::process::Command;

use crate::common::scrub_ambient_aiperf_env;

const CANARY: &str = "sk-CONTROLLER-CARRIER-SECRET";

/// Run the controller role on `input` and return its stderr; the role must
/// refuse the input.
fn controller_refusal(input: &str) -> String {
    let directory = tempfile::tempdir().expect("run carrier directory");
    let path = directory.path().join("run_config.json");
    fs::write(&path, input).expect("write run carrier");
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["controller", "--benchmark-run"])
        .arg(&path)
        .env_remove("PYTHONPATH")
        .env("AIPERF_PYTHON", "this-python-does-not-exist");
    scrub_ambient_aiperf_env(&mut command);
    let output = command.output().expect("run native aiperf controller role");
    assert!(
        !output.status.success(),
        "the controller role must refuse {input}: {output:?}"
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn assert_safe_version_guidance(stderr: &str) {
    assert!(
        stderr.contains("deploy the operator and controller from the same aiperf version"),
        "the refusal must explain how to correct version skew: {stderr}"
    );
    assert!(
        !stderr.contains(CANARY),
        "the refusal must not echo authored values or map keys: {stderr}"
    );
}

/// A `RunRequestV2` wrapper is the controller-to-worker-group boundary shape,
/// never the mounted carrier. Name it instead of an unrelated unknown field.
#[test]
fn a_run_request_wrapper_is_named_as_the_wrong_carrier() {
    let stderr = controller_refusal(r#"{"protocol_version":2,"run":{}}"#);
    assert!(
        stderr.contains("RunRequestV2"),
        "the refusal must recognise the wrapper and say the carrier is a bare \
         BenchmarkRun, not an unknown field: {stderr}"
    );
    assert_safe_version_guidance(&stderr);
}

/// A future projection version is refused with static deployment guidance,
/// not an echo of the authored carrier or a downgrade to bare-run decoding.
#[cfg(feature = "distributed")]
#[test]
fn an_unknown_projection_version_has_value_free_deployment_guidance() {
    let stderr = controller_refusal(&format!(
        r#"{{"kind":"aiperf.controller-projection","version":2,"projection":{{"api_key":"{CANARY}"}}}}"#,
    ));
    assert!(
        stderr.contains("unknown controller projection kind or version")
            && stderr.contains("incompatible aiperf version"),
        "the refusal must identify an incompatible controller projection: {stderr}"
    );
    assert_safe_version_guidance(&stderr);
}

/// Invalid framing and discriminators are untrusted content too. Neither the
/// decoder nor its CLI context may echo them or fall back to a bare run.
#[cfg(feature = "distributed")]
#[test]
fn malformed_projection_guidance_never_echoes_authored_content() {
    for input in [
        format!(r#"{{"kind":"{CANARY}","version":1,"projection":{{}}}}"#),
        format!(
            r#"{{"kind":"aiperf.controller-projection","version":"{CANARY}","projection":{{}}}}"#,
        ),
        format!(
            r#"{{"kind":"aiperf.controller-projection","version":1,"projection":{{}},"{CANARY}":true}}"#,
        ),
    ] {
        let stderr = controller_refusal(&input);
        assert!(
            stderr.contains("controller projection")
                && stderr.contains("incompatible aiperf version")
                && !stderr.contains("invalid controller BenchmarkRun"),
            "a malformed projection must not downgrade to a bare run: {stderr}"
        );
        assert_safe_version_guidance(&stderr);
    }
}

/// A strict decode failure identifies the schema field and gives a remedy,
/// without claiming that every invalid authored run proves release skew.
#[test]
fn a_bare_run_that_fails_decoding_points_at_release_skew() {
    let stderr = controller_refusal(&format!(r#"{{"benchmark_id":"{CANARY}"}}"#));
    assert!(
        stderr.contains("missing_field at `artifact_dir`")
            && stderr.contains("BenchmarkRun contract"),
        "the refusal must identify the mounted run's contract mismatch: {stderr}"
    );
    assert_safe_version_guidance(&stderr);
}

/// Raw serde errors can include invalid values or unknown keys. Exercise both
/// through the executable, retaining only the closed code and safe field path.
#[test]
fn bare_run_guidance_never_echoes_authored_values_or_keys() {
    for (input, diagnostic) in [
        (
            format!(r#"{{"benchmark_id":"b","trial":"{CANARY}"}}"#),
            "invalid_type at `trial`",
        ),
        (format!(r#"{{"{CANARY}":true}}"#), "unknown_field at `*`"),
    ] {
        let stderr = controller_refusal(&input);
        assert!(stderr.contains(diagnostic), "{stderr}");
        assert_safe_version_guidance(&stderr);
    }
}
