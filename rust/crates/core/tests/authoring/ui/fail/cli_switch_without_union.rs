// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` declaring `cli_switch` without `union = bool_or` must
//! fail at parse time: the switch is defined as the CLI spelling of the
//! union's flag variant, so it has no meaning on a plain section.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(
        key = "alpha",
        cli_switch = "alpha",
        cli_switch_help = "Enable the alpha section",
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
