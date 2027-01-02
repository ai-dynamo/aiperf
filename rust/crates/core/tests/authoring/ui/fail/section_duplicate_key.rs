// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Two `section(...)` items declaring the same key must fail at block parse
//! time: one authored section node cannot route to two generated section
//! declarations. The error names both the duplicate and the first item.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha");
    section(key = "alpha");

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
