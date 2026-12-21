// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` alias that spells the same as a flat canonical key or
//! alias in the same owner block must fail at declaration time: the closed
//! decoder would otherwise route one authored spelling to two generated
//! fields.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", aliases = ["timeout"]);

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

    /// An unrelated flat leaf whose canonical key the section alias repeats.
    #[option(
        yaml(canonical = "timeout"),
        absence = default(default_timeout_seconds),
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["30"],
            yaml_invalid = ["bogus"],
        ),
    )]
    timeout_seconds: f64;
}

fn main() {}
