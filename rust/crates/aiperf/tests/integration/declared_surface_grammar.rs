// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Declared command surfaces parse through clap: a repeated single-value
//! flag is refused and a value starting with `-` is not swallowed verbatim
//! as the preceding flag's value.

use std::process::{Command, Output};

fn aiperf(args: &[&str]) -> Output {
    Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .env("AIPERF_PYTHON", "this-python-does-not-exist")
    .output()
    .expect("spawn aiperf")
}

#[test]
fn chat_refuses_a_repeated_model_flag() {
    let output = aiperf(&["chat", "--model", "a", "--model", "b"]);
    assert_eq!(
        output.status.code(),
        Some(2),
        "a repeated --model is a clap usage error: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
    assert!(
        stderr.contains("--model") && stderr.contains("cannot be used multiple times"),
        "the refusal names the repeated flag: {stderr}"
    );
}

#[test]
fn synthesize_refuses_a_hyphen_prefixed_value() {
    let output = aiperf(&["synthesize", "--max-isl", "-1"]);
    assert_eq!(
        output.status.code(),
        Some(2),
        "a hyphen-prefixed value is a clap usage error: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        !output.status.success(),
        "synthesize --max-isl -1 must not parse verbatim"
    );
}
