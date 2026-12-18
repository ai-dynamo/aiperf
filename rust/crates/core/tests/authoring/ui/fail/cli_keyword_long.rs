// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A CLI long spelling that derives a Rust keyword as the generated Clap
//! field name must fail at declaration time with a clean diagnostic instead
//! of panicking `format_ident!` or surfacing as an expansion parse error.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(long = "type", help = "derives the `type` keyword as a field name"),
        absence = required,
        validate = validate_type,
        auto = forbidden,
        samples(
            cli_valid = ["5"],
            cli_invalid = ["0"],
        ),
    )]
    type_limit: u64;
}

fn main() {}
