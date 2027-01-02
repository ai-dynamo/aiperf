// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An empty `heading` string in a `cli(...)` surface must fail at parse
//! time: every visible flag needs a help group.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "empty-heading",
            help = "A flag grouped under an empty heading",
            heading = "",
        ),
        absence = required,
        validate = validate_empty_heading,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    empty_heading: u64;
}

fn main() {}
