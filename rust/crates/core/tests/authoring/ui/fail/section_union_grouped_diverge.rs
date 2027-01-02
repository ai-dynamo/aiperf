// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Members of one `union = bool_or` section declaring different grouped
//! policy functions must fail at declaration time: the grouped function is
//! the descriptor record of the section's wire-struct default owner and
//! must be unanimous per section.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", union = bool_or);

    /// The first member.
    #[option(
        yaml(canonical = "alpha.enabled"),
        absence = grouped(alpha_section_default),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["true"],
            yaml_invalid = ["bogus"],
        ),
    )]
    alpha_enabled: bool;

    /// The diverging member.
    #[option(
        yaml(canonical = "alpha.name"),
        absence = grouped(other_section_default),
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
