// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` declaring `cli_switch_help` without `cli_switch` must
//! fail at parse time: a help text without a switch has nothing to
//! annotate.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", union = bool_or, cli_switch_help = "Enable the alpha section");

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
