// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` `cli_switch` spelling carrying the leading `--` must
//! fail at parse time: the declaration names the bare long spelling and the
//! generated clap attribute adds the dashes.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(
        key = "alpha",
        union = bool_or,
        cli_switch = "--alpha",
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
