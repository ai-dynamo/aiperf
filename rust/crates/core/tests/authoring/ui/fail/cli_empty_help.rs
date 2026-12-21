// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An empty `help` string in a `cli(...)` surface must fail at parse time:
//! every visible flag needs user-facing help text.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(long = "empty-help", help = ""),
        absence = required,
        validate = validate_empty_help,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    empty_help: u64;
}

fn main() {}
