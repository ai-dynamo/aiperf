// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An empty `cli_switch_help` string in a `section(...)` declaration must
//! fail at parse time: the generated switch flag needs user-facing help
//! text.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(
        key = "alpha",
        union = bool_or,
        cli_switch = "alpha",
        cli_switch_help = "",
    );

    /// The section member.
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
}

fn main() {}
