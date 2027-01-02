// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `detect` auto policy on an authored-wrap owner's CLI surface without
//! `construct` requires a plain `String` fragment field: the generated
//! token mapping compares the fragment field against the exact `auto`
//! token, which a non-`String` field has no honest grammar for.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "request-timeout-seconds",
            help = "Maximum time in seconds to wait for a single request to complete",
        ),
        absence = default(default_timeout_seconds),
        validate = accept_any_authored_value,
        auto = detect("endpoint_urls"),
        samples(
            cli_valid = ["5"],
            cli_invalid = [],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
