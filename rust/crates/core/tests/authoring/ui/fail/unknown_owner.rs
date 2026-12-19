// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An unknown partial canonical owner must fail to compile at declaration
//! time rather than surfacing as unresolved generated paths.

use aiperf_core::canonical_options;

canonical_options! {
    owner = telemetry;

    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "Maximum time in seconds to wait for a single request to complete",
        ),
        absence = default(default_timeout_seconds),
        validate = validate_timeout_seconds,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
