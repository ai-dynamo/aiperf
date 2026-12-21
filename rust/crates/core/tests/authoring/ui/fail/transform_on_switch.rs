// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `switch` CLI surface authors no value, so declaring a stored-form
//! `transform` on it must fail at declaration time rather than emit a hook
//! with nothing to transform.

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
        transform = transform_trim,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    limiter: bool;
}

fn main() {}
