// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `switch` CLI surface on a non-boolean option must fail at declaration
//! time: the shape exists to reproduce the valueless boolean flag surface, so
//! it is restricted to `bool` and `Option<bool>` declarations.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        cli(
            long = "limiter",
            help = "Limit the request rate",
            shape = "switch",
        ),
        yaml(canonical = "limiter"),
        absence = required,
        validate = validate_limiter,
        auto = forbidden,
        samples(
            yaml_valid = ["0.9"],
            yaml_invalid = ["bogus"],
        ),
    )]
    limiter: f64;
}

fn main() {}
