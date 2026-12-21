// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` declaring `wire = ...` while carrying no CLI surface
//! (no `cli_switch`, no member flag) must fail at declaration time: the
//! wire struct names the CLI overlay construction's payload, which a
//! CLI-less section never builds.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", union = bool_or, wire = some::WireStruct);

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
