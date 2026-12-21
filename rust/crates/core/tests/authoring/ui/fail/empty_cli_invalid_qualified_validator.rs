// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The accept-any relaxation fails closed on the validator's spelling: only the
//! unqualified `accept_any_authored_value` ident permits an empty
//! `cli_invalid` list. A qualified path spelling of the same function
//! name keeps the non-empty requirement — the macro cannot see what a
//! qualified path resolves to, so it must not guess.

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
        validate = validators::accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = [],
            yaml_valid = ["30"],
            yaml_invalid = ["-1"],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
