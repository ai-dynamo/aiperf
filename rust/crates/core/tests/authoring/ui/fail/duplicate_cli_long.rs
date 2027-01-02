// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two options in one owner block with the same CLI long spelling must fail
//! to compile.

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
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    timeout_seconds: f64;

    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "A duplicate spelling of the timeout flag",
        ),
        absence = default(default_other_seconds),
        validate = validate_other_seconds,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    other_seconds: f64;
}

fn main() {}
