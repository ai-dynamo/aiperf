// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A CLI surface on a member of a non-union section must fail at
//! declaration time: member CLI surfaces feed the section's group fold,
//! which is defined as the union flag variant's CLI spelling, so only
//! `union = bool_or` sections carry member flags.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", wire = some::WireStruct);

    /// The offending member.
    #[option(
        cli(long = "alpha-name", help = "The alpha name"),
        yaml(canonical = "alpha.name"),
        absence = grouped(alpha_section_default),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            cli_valid = ["x"],
            cli_invalid = [""],
            yaml_valid = ["x"],
            yaml_invalid = ["1"],
        ),
    )]
    alpha_name: String;
}

fn main() {}
