// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A canonical option without an `auto` policy must fail to compile.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "Maximum time in seconds to wait for a single request to complete",
        ),
        yaml(canonical = "timeout"),
        absence = default(default_timeout_seconds),
        validate = validate_timeout_seconds,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
