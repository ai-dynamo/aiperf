// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` declaring `cli_switch` without `cli_switch_help` must
//! fail at parse time: the generated clap field requires its help text.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", union = bool_or, cli_switch = "alpha");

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
