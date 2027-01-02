// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A canonical YAML key nested deeper than one section must fail to compile
//! at declaration time: the grammar supports flat keys and one-level
//! `<section>.<leaf>` keys only.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    #[option(
        yaml(canonical = "window.steadyState.fraction"),
        absence = default(default_fraction),
        validate = validate_fraction,
        auto = forbidden,
        samples(
            yaml_valid = ["0.9"],
            yaml_invalid = ["bogus"],
        ),
    )]
    fraction: f64;
}

fn main() {}
