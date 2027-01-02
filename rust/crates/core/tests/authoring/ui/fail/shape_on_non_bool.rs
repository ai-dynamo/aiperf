// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A non-`bool` option declaring a boolean-only CLI shape must fail at
//! declaration time: the `optional_value` and `switch` shapes exist to
//! reproduce the two boolean CLI surfaces.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "Maximum time in seconds to wait for a single request to complete",
            shape = "optional_value",
        ),
        absence = required,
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
