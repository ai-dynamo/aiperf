// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two options in one owner block accepting the same YAML key must fail to
//! compile.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        yaml(canonical = "timeout"),
        absence = default(default_timeout_seconds),
        validate = validate_timeout_seconds,
        auto = forbidden,
        samples(
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    timeout_seconds: f64;

    #[option(
        yaml(canonical = "timeout"),
        absence = default(default_other_seconds),
        validate = validate_other_seconds,
        auto = forbidden,
        samples(
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    other_seconds: f64;
}

fn main() {}
