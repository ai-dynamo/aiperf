// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` declaring both `apply = manual` and `union` must fail
//! at parse time: hand consumption owns the store the generated union apply
//! arms serve.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", apply = manual, union = bool_or);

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
