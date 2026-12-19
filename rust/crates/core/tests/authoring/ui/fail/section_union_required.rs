// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `absence = required` member of a `union = bool_or` section must fail
//! at declaration time: a union section's members are unanimously
//! `absence = grouped(<fn>)`, since the union materializes the section
//! default as a whole.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", union = bool_or);

    /// The offending member.
    #[option(
        yaml(canonical = "alpha.name"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["x"],
            yaml_invalid = ["1"],
        ),
    )]
    alpha_name: String;
}

fn main() {}
