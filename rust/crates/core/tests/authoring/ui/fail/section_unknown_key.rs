// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` item whose key prefixes no option's dotted
//! `yaml(canonical = ...)` key must fail at declaration time: the section
//! would own an empty member set, so the authored node could never decode
//! through any generated leaf.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "ghost");

    /// An unrelated flat leaf.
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
