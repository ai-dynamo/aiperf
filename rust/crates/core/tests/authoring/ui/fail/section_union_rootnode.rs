// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `union = bool_or` section on a RootNode-shape owner must fail at
//! declaration time: the union applies onto an `Option` resolved section,
//! which a RootNode config/CLI replacement-root pair is not.

use aiperf_core::canonical_options;

canonical_options! {
    owner = benchmark;

    section(key = "limits", union = bool_or);

    /// The section member.
    #[option(
        yaml(canonical = "limits.depth"),
        absence = grouped(limits_section_default),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["3"],
            yaml_invalid = ["bogus"],
        ),
    )]
    limits_depth: u32;
}

fn main() {}
