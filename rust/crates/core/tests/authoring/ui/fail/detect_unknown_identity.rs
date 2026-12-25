// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `detect` auto policy whose identity names no `DetectionTarget` arm
//! must fail closed at declaration time, naming the supported set.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "Maximum time in seconds to wait for a single request to complete",
        ),
        absence = default(default_timeout_seconds),
        validate = validate_timeout_seconds,
        auto = detect("endpoint_timeout"),
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
