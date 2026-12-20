// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A `section(...)` declaring both `apply = manual` and `wire` must fail at
//! parse time: the wire struct names the generated CLI overlay
//! construction's payload, which a hand-consumed section never emits.

use aiperf_core::canonical_options;

canonical_options! {
    owner = endpoint;

    section(key = "alpha", apply = manual, wire = some::WireStruct);

    /// The section member.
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
