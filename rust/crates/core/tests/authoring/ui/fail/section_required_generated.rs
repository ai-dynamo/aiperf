// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An `absence = required` member of a declared section whose apply is
//! generated (not `apply = manual`) must fail at declaration time: serde's
//! missing-field rejection is expressible only where hand consumption reads
//! the section struct.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha");

    /// The offending member.
    #[option(
        yaml(canonical = "alpha.name"),
        absence = required,
        validate = accept_any_authored_value,
        auto = forbidden,
        samples(
            yaml_valid = ["x"],
            yaml_invalid = ["1"],
        ),
    )]
    alpha_name: String;
}

fn main() {}
