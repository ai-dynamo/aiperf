// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An empty `cli_invalid` list is permitted only when the declaration's
//! canonical validator is the unqualified `accept_any_authored_value` (the
//! accept-any relaxation: such a leaf accepts every value of its type, so the
//! negative-path grammar has no honest sample). Any other validator keeps
//! the non-empty requirement.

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
